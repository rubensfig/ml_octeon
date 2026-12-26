/* SPDX-License-Identifier: BSD-3-Clause
 * mlbench: Track A microbenchmark for the Octeon ML engine (MLIP) through rte_mldev.
 *
 * One pinned core, one queue pair, one model compiled with a fixed batch b. Three modes:
 *   engine  A1: inputs quantized once; keep D requests in flight; engine throughput and per-request latency.
 *   full    A2: per request, on the core: fill (copy b samples) -> quantize -> enqueue -> wait -> dequeue ->
 *               dequantize, each timed with rte_rdtsc; host cycles per inference = what the ARM still pays.
 *   load    A5: Poisson arrivals of single inferences at rate R; a batch is sent when b are waiting or the
 *               oldest has waited T us (partial batches padded); latency per inference and host cycles.
 * Output: one CSV row per run (appended to --csv), plus a parity check of the first batch against a
 * fp32 reference (max abs error), when --ref is given.
 *
 * usage: mlbench <EAL args> -- --model m.bin --input in.f32 [--ref ref.f32] [--mode engine|full|load]
 *        [--ops N] [--depth D] [--rate R] [--timeout-us T] [--secs S] [--label L] [--csv out.csv] [--ghz G]
 */
#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <rte_common.h>
#include <rte_cycles.h>
#include <rte_eal.h>
#include <rte_errno.h>
#include <rte_lcore.h>
#include <rte_memzone.h>
#include <rte_mempool.h>
#include <rte_mldev.h>

#define MAX_IO     32
#define MAX_SLOTS  64
#define MAX_BATCH  1024
#define MAX_LAT    (4u << 20)
#define MAX_PEND   (1u << 16)

struct slot {
	struct rte_ml_op *op;
	uint8_t *qin, *qout;
	float *din, *dout;
	struct rte_ml_buff_seg qin_s[MAX_IO], qout_s[MAX_IO], din_s[MAX_IO], dout_s[MAX_IO];
	struct rte_ml_buff_seg *qin_p[MAX_IO], *qout_p[MAX_IO], *din_p[MAX_IO], *dout_p[MAX_IO];
	uint64_t t_enq;
	uint64_t arr[MAX_BATCH];
	uint32_t nreal;
	int busy;
};

static struct {
	const char *model, *input, *ref, *mode, *label, *csv;
	uint64_t ops; uint32_t depth; double rate, timeout_us, secs, ghz;
} opt = { .mode = "full", .label = "", .csv = "mlbench.csv", .ops = 20000, .depth = 1,
	  .rate = 4000, .timeout_us = 1000, .secs = 10 };

static int16_t dev = 0;
static uint16_t mid;
static struct rte_ml_dev_info dinfo;
static struct rte_ml_model_info minfo;
static uint32_t batch, in_elems_batch, out_elems_batch, sample_elems;
static uint64_t inp_qsize, out_qsize;
static float *samples; static uint64_t nsamples, next_sample;
static struct slot slots[MAX_SLOTS];
static double *lat; static uint64_t nlat;

/* core clock in GHz: --ghz, else cpufreq of this core. rte_rdtsc on arm64 reads the generic timer (fixed frequency,
 * often 100 MHz-1 GHz), not core cycles, so tick counts are converted: core cycles = ticks x core_hz / tsc_hz. */
static double core_ghz(void)
{
	if (opt.ghz > 0) return opt.ghz;
	char p[128]; const char *n[] = { "cpuinfo_cur_freq", "scaling_cur_freq", "cpuinfo_max_freq" };
	for (unsigned i = 0; i < 3; i++) {
		snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%u/cpufreq/%s", rte_lcore_id(), n[i]);
		FILE *f = fopen(p, "r"); long khz;
		if (f && fscanf(f, "%ld", &khz) == 1 && khz > 0) { fclose(f); return khz / 1e6; }
		if (f) fclose(f);
	}
	return 0;
}

static void die(const char *m, int rc) { fprintf(stderr, "mlbench: %s (%d: %s)\n", m, rc, strerror(rc < 0 ? -rc : rc)); exit(1); }

static void *read_file(const char *p, size_t *sz)
{
	FILE *f = fopen(p, "rb"); if (!f) die(p, errno);
	fseek(f, 0, SEEK_END); *sz = ftell(f); fseek(f, 0, SEEK_SET);
	void *b = malloc(*sz); if (!b || fread(b, 1, *sz, f) != *sz) die("read", EIO);
	fclose(f); return b;
}

static void *mz(const char *name, size_t len)
{
	const struct rte_memzone *z = rte_memzone_reserve_aligned(name, len, rte_socket_id(), RTE_MEMZONE_IOVA_CONTIG,
								  RTE_MAX(dinfo.align_size, (uint16_t)64));
	if (!z) die("memzone", rte_errno);
	memset(z->addr, 0, len); return z->addr;
}

/* segment lists for one buffer: packed = one segment, split = one aligned segment per input/output */
static void segs(struct rte_ml_buff_seg *s, struct rte_ml_buff_seg **p, void *base, int is_in, int quantized)
{
	uint32_t n = is_in ? minfo.nb_inputs : minfo.nb_outputs;
	const struct rte_ml_io_info *io = is_in ? minfo.input_info : minfo.output_info;
	if (minfo.io_layout == RTE_ML_IO_LAYOUT_PACKED || n == 1) {
		uint64_t len = 0;
		for (uint32_t i = 0; i < n; i++) len += quantized ? io[i].size : io[i].nb_elements * sizeof(float);
		s[0] = (struct rte_ml_buff_seg){ .addr = base, .iova_addr = rte_mem_virt2iova(base), .length = len, .next = NULL };
		p[0] = &s[0];
		return;
	}
	uint64_t off = 0;
	for (uint32_t i = 0; i < n; i++) {
		uint64_t len = quantized ? io[i].size : io[i].nb_elements * sizeof(float);
		s[i] = (struct rte_ml_buff_seg){ .addr = (uint8_t *)base + off, .iova_addr = rte_mem_virt2iova((uint8_t *)base + off),
						 .length = len, .next = NULL };
		p[i] = &s[i];
		off += quantized ? RTE_ALIGN_CEIL(len, dinfo.align_size) : len;
	}
}

static void fill(struct slot *s, uint32_t n)  /* copy n samples (cyclic), pad the rest of the batch with the last one */
{
	for (uint32_t i = 0; i < batch; i++) {
		uint64_t k = (i < n) ? (next_sample++ % nsamples) : ((next_sample - 1) % nsamples);
		memcpy(s->din + (uint64_t)i * sample_elems, samples + k * sample_elems, sample_elems * sizeof(float));
	}
}

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double pct(double q) { if (!nlat) return NAN; qsort(lat, nlat, sizeof(double), cmpd); return lat[(uint64_t)(q * (nlat - 1))]; }
static void add_lat(double us) { if (nlat < MAX_LAT) lat[nlat++] = us; }

static double parity(struct slot *s)
{
	if (!opt.ref) return NAN;
	size_t sz; float *r = read_file(opt.ref, &sz);
	uint64_t n = RTE_MIN(sz / sizeof(float), (uint64_t)out_elems_batch); double m = 0;
	for (uint64_t i = 0; i < n; i++) m = RTE_MAX(m, fabs((double)s->dout[i] - r[i]));
	free(r); return m;
}

static int done(struct slot *s, struct rte_ml_op *op)
{
	if (op->status != RTE_ML_OP_STATUS_SUCCESS) {
		struct rte_ml_op_error e; rte_ml_op_error_get(dev, op, &e);
		fprintf(stderr, "op error: %s\n", e.message); return -1;
	}
	(void)s; return 0;
}

int main(int argc, char **argv)
{
	int rc = rte_eal_init(argc, argv);
	if (rc < 0) die("EAL", rc);
	argc -= rc; argv += rc;
	static struct option lo[] = { {"model",1,0,'m'}, {"input",1,0,'i'}, {"ref",1,0,'r'}, {"mode",1,0,'M'}, {"ops",1,0,'n'},
		{"depth",1,0,'d'}, {"rate",1,0,'R'}, {"timeout-us",1,0,'T'}, {"secs",1,0,'s'}, {"label",1,0,'l'}, {"csv",1,0,'o'}, {"ghz",1,0,'g'}, {0,0,0,0} };
	int c;
	while ((c = getopt_long(argc, argv, "", lo, NULL)) != -1) switch (c) {
		case 'm': opt.model = optarg; break;      case 'i': opt.input = optarg; break;
		case 'r': opt.ref = optarg; break;        case 'M': opt.mode = optarg; break;
		case 'n': opt.ops = strtoull(optarg, 0, 0); break; case 'd': opt.depth = atoi(optarg); break;
		case 'R': opt.rate = atof(optarg); break; case 'T': opt.timeout_us = atof(optarg); break;
		case 's': opt.secs = atof(optarg); break; case 'l': opt.label = optarg; break;
		case 'o': opt.csv = optarg; break;        case 'g': opt.ghz = atof(optarg); break;
		default: die("bad option", EINVAL);
	}
	if (!opt.model || !opt.input) die("--model and --input are required", EINVAL);
	if (opt.depth < 1 || opt.depth > MAX_SLOTS) die("depth 1..64", EINVAL);

	/* device: one model, one queue pair */
	if (rte_ml_dev_count() < 1) die("no ML device", ENODEV);
	if ((rc = rte_ml_dev_info_get(dev, &dinfo))) die("info", rc);
	struct rte_ml_dev_config dc = { .socket_id = rte_socket_id(), .nb_models = 1, .nb_queue_pairs = 1 };
	if ((rc = rte_ml_dev_configure(dev, &dc))) die("configure", rc);
	struct rte_ml_dev_qp_conf qc = { .nb_desc = RTE_MIN(dinfo.max_desc, (uint16_t)1024), .cb = NULL };
	if ((rc = rte_ml_dev_queue_pair_setup(dev, 0, &qc, rte_socket_id()))) die("qp setup", rc);
	if ((rc = rte_ml_dev_start(dev))) die("dev start", rc);

	struct rte_ml_model_params mp; mp.addr = read_file(opt.model, &mp.size);
	if ((rc = rte_ml_model_load(dev, &mp, &mid))) die("model load", rc);
	free(mp.addr);
	if ((rc = rte_ml_model_start(dev, mid))) die("model start", rc);
	if ((rc = rte_ml_model_info_get(dev, mid, &minfo))) die("model info", rc);
	if (minfo.nb_inputs > MAX_IO || minfo.nb_outputs > MAX_IO) die("too many inputs/outputs", E2BIG);

	batch = minfo.min_batches ? minfo.min_batches : 1;
	in_elems_batch = out_elems_batch = 0; inp_qsize = out_qsize = 0;
	for (uint32_t i = 0; i < minfo.nb_inputs; i++) {
		in_elems_batch += minfo.input_info[i].nb_elements;
		inp_qsize += minfo.io_layout == RTE_ML_IO_LAYOUT_PACKED ? minfo.input_info[i].size
							      : RTE_ALIGN_CEIL(minfo.input_info[i].size, dinfo.align_size);
	}
	for (uint32_t i = 0; i < minfo.nb_outputs; i++) {
		out_elems_batch += minfo.output_info[i].nb_elements;
		out_qsize += minfo.io_layout == RTE_ML_IO_LAYOUT_PACKED ? minfo.output_info[i].size
							       : RTE_ALIGN_CEIL(minfo.output_info[i].size, dinfo.align_size);
	}
	/* io_info covers the whole compiled batch; a sample is 1/b of it (models are compiled with batch in the shape) */
	uint32_t file_batch = 1;
	for (uint32_t d = 0; d < minfo.input_info[0].nb_dims; d++) if (d == 0) file_batch = minfo.input_info[0].shape[0];
	if (file_batch > 1 && file_batch != batch) batch = file_batch;
	if (batch > MAX_BATCH) die("batch too large", E2BIG);
	sample_elems = in_elems_batch / batch;

	printf("model %s: layout %s, min/max batches %u/%u, batch used %u, sample %u floats\n", minfo.name,
	       minfo.io_layout == RTE_ML_IO_LAYOUT_PACKED ? "packed" : "split", minfo.min_batches, minfo.max_batches,
	       batch, sample_elems);
	for (uint32_t i = 0; i < minfo.nb_inputs; i++) {
		printf("  in[%u] %s dims", i, minfo.input_info[i].name);
		for (uint32_t d = 0; d < minfo.input_info[i].nb_dims; d++) printf(" %u", minfo.input_info[i].shape[d]);
		printf(" elems %" PRIu64 " qsize %" PRIu64 " type %d\n", minfo.input_info[i].nb_elements,
		       minfo.input_info[i].size, minfo.input_info[i].type);
	}
	for (uint32_t i = 0; i < minfo.nb_outputs; i++)
		printf("  out[%u] %s elems %" PRIu64 " qsize %" PRIu64 " type %d\n", i, minfo.output_info[i].name,
		       minfo.output_info[i].nb_elements, minfo.output_info[i].size, minfo.output_info[i].type);

	size_t sz; samples = read_file(opt.input, &sz);
	nsamples = sz / sizeof(float) / sample_elems;
	if (!nsamples) die("input file smaller than one sample", EINVAL);

	struct rte_mempool *pool = rte_ml_op_pool_create("mlb_ops", 2 * MAX_SLOTS, 0, 0, rte_socket_id());
	if (!pool) die("op pool", rte_errno);
	uint32_t nslots = !strcmp(opt.mode, "full") ? 1 : opt.depth;
	for (uint32_t i = 0; i < nslots; i++) {
		struct slot *s = &slots[i]; char nm[RTE_MEMZONE_NAMESIZE];
		snprintf(nm, sizeof nm, "mlb_qi%u", i); s->qin = mz(nm, inp_qsize);
		snprintf(nm, sizeof nm, "mlb_qo%u", i); s->qout = mz(nm, out_qsize);
		s->din = calloc(in_elems_batch, sizeof(float)); s->dout = calloc(out_elems_batch, sizeof(float));
		segs(s->qin_s, s->qin_p, s->qin, 1, 1);  segs(s->qout_s, s->qout_p, s->qout, 0, 1);
		segs(s->din_s, s->din_p, s->din, 1, 0);  segs(s->dout_s, s->dout_p, s->dout, 0, 0);
		if (rte_mempool_get(pool, (void **)&s->op)) die("op get", ENOMEM);
		s->op->model_id = mid; s->op->nb_batches = minfo.min_batches; s->op->mempool = pool;
		s->op->input = s->qin_p; s->op->output = s->qout_p; s->op->user_u64 = i;
	}
	lat = malloc(sizeof(double) * MAX_LAT);
	double hz = rte_get_tsc_hz(), cyc2us = 1e6 / hz;
	uint64_t c_fill = 0, c_q = 0, c_enq = 0, c_deq = 0, c_dq = 0, c_wait = 0, inferences = 0, nops = 0, real_inf = 0, padded = 0;
	double err = NAN, wall = 0;
	struct rte_ml_op *out[MAX_SLOTS];

	if (!strcmp(opt.mode, "engine")) {                      /* A1 */
		for (uint32_t i = 0; i < nslots; i++) { fill(&slots[i], batch);
			rte_ml_io_quantize(dev, mid, slots[i].din_p, slots[i].qin_p); }
		uint64_t sub = 0, comp = 0, t0 = rte_rdtsc(); uint32_t free_i = 0;
		while (comp < opt.ops) {
			while (sub - comp < nslots && sub < opt.ops) {
				struct slot *s = &slots[free_i]; free_i = (free_i + 1) % nslots;
				s->t_enq = rte_rdtsc();
				while (rte_ml_enqueue_burst(dev, 0, &s->op, 1) == 0) ;
				sub++;
			}
			uint16_t k = rte_ml_dequeue_burst(dev, 0, out, nslots);
			uint64_t now = rte_rdtsc();
			for (uint16_t j = 0; j < k; j++) {
				struct slot *s = &slots[out[j]->user_u64];
				if (done(s, out[j]))
					exit(1);
				add_lat((now - s->t_enq) * cyc2us);
				comp++;
			}
		}
		wall = (rte_rdtsc() - t0) / hz; nops = comp; inferences = comp * batch; real_inf = inferences;
		rte_ml_io_dequantize(dev, mid, slots[0].qout_p, slots[0].dout_p); err = parity(&slots[0]);
	} else if (!strcmp(opt.mode, "full")) {                 /* A2 */
		struct slot *s = &slots[0]; uint64_t t0 = rte_rdtsc();
		for (uint64_t n = 0; n < opt.ops; n++) {
			uint64_t a = rte_rdtsc(); fill(s, batch);
			uint64_t b = rte_rdtsc(); rte_ml_io_quantize(dev, mid, s->din_p, s->qin_p);
			uint64_t c2 = rte_rdtsc(); while (rte_ml_enqueue_burst(dev, 0, &s->op, 1) == 0) ;
			uint64_t d = rte_rdtsc(), e, f; uint16_t k;
			for (;;) { e = rte_rdtsc(); k = rte_ml_dequeue_burst(dev, 0, out, 1); f = rte_rdtsc(); if (k) break; c_wait += f - e; }
			if (done(s, out[0])) exit(1);
			uint64_t g = rte_rdtsc(); rte_ml_io_dequantize(dev, mid, s->qout_p, s->dout_p); uint64_t h = rte_rdtsc();
			c_fill += b - a; c_q += c2 - b; c_enq += d - c2; c_deq += f - e; c_dq += h - g; c_wait += e - d;
			add_lat((h - a) * cyc2us);
			if (n == 0) { next_sample = batch; err = parity(s); }
		}
		wall = (rte_rdtsc() - t0) / hz; nops = opt.ops; inferences = nops * batch; real_inf = inferences;
	} else if (!strcmp(opt.mode, "load")) {                 /* A5 */
		uint64_t *pend = malloc(sizeof(uint64_t) * MAX_PEND); uint64_t ph = 0, pt = 0, drops = 0;
		uint64_t t0 = rte_rdtsc(), tend = t0 + (uint64_t)(opt.secs * hz), tout = (uint64_t)(opt.timeout_us * 1e-6 * hz);
		double mean_gap = hz / opt.rate; uint64_t next_arr = t0; uint32_t inflight = 0;
		srand48(1);
		while (1) {
			uint64_t now = rte_rdtsc();
			if (now < tend) while (next_arr <= now) {
				if (pt - ph < MAX_PEND) pend[pt++ % MAX_PEND] = next_arr; else drops++;
				next_arr += (uint64_t)(-log(1.0 - drand48()) * mean_gap) + 1;
			}
			uint64_t npend = pt - ph;
			if (npend && inflight < nslots && (npend >= batch || now - pend[ph % MAX_PEND] >= tout || now >= tend)) {
				struct slot *s = NULL;
				for (uint32_t i = 0; i < nslots; i++) if (!slots[i].busy) { s = &slots[i]; break; }
				uint32_t n = (uint32_t)RTE_MIN(npend, (uint64_t)batch);
				uint64_t a = rte_rdtsc();
				for (uint32_t i = 0; i < n; i++) s->arr[i] = pend[ph++ % MAX_PEND];
				s->nreal = n; padded += batch - n; fill(s, n);
				uint64_t b = rte_rdtsc(); rte_ml_io_quantize(dev, mid, s->din_p, s->qin_p);
				uint64_t c2 = rte_rdtsc(); while (rte_ml_enqueue_burst(dev, 0, &s->op, 1) == 0) ;
				uint64_t d = rte_rdtsc();
				c_fill += b - a; c_q += c2 - b; c_enq += d - c2; s->busy = 1; inflight++;
			}
			if (inflight) {
				uint64_t e = rte_rdtsc(); uint16_t k = rte_ml_dequeue_burst(dev, 0, out, nslots); uint64_t f = rte_rdtsc();
				if (k) c_deq += f - e;
				for (uint16_t j = 0; j < k; j++) { struct slot *s = &slots[out[j]->user_u64];
					if (done(s, out[j])) exit(1);
					uint64_t g = rte_rdtsc(); rte_ml_io_dequantize(dev, mid, s->qout_p, s->dout_p); uint64_t h = rte_rdtsc();
					c_dq += h - g;
					for (uint32_t i = 0; i < s->nreal; i++) add_lat((h - s->arr[i]) * cyc2us);
					real_inf += s->nreal; nops++; s->busy = 0; inflight--; }
			}
			if (now >= tend && pt == ph && !inflight) break;
		}
		wall = (rte_rdtsc() - t0) / hz; inferences = nops * batch;
		if (drops) fprintf(stderr, "mlbench: %" PRIu64 " arrivals dropped (pending queue full)\n", drops);
	} else die("mode must be engine, full or load", EINVAL);

	double ghz = core_ghz(), k = ghz > 0 ? ghz * 1e9 / hz : 1.0;   /* ticks -> core cycles (1.0: clock unknown, ticks kept) */
	if (ghz <= 0) fprintf(stderr, "mlbench: core clock unknown, *_cyc_inf are timer ticks; pass --ghz\n");
	double ninf = (double)(real_inf ? real_inf : 1) / k;
	double host = (double)(c_q + c_enq + c_deq + c_dq) / ninf;
	FILE *o = fopen(opt.csv, "a"); if (!o) die(opt.csv, errno);
	fseek(o, 0, SEEK_END);
	if (ftell(o) == 0)
		fprintf(o, "label,mode,batch,depth,ops,inferences,wall_s,inf_per_s,lat_p50_us,lat_p99_us,fill_cyc_inf,q_cyc_inf,"
			   "enq_cyc_inf,deq_cyc_inf,dq_cyc_inf,host_cyc_inf,wait_cyc_inf,rate_offered,timeout_us,pad_share,"
			   "max_abs_err,tsc_hz,io_layout,inp_qsize,out_qsize,ghz,host_ns_inf\n");
	fprintf(o, "%s,%s,%u,%u,%" PRIu64 ",%" PRIu64 ",%.6f,%.1f,%.3f,%.3f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.4f,%.6g,%.0f,%s,%" PRIu64 ",%" PRIu64 ",%.3f,%.1f\n",
		opt.label, opt.mode, batch, nslots, nops, real_inf, wall, real_inf / wall, pct(0.5), pct(0.99),
		c_fill / ninf, c_q / ninf, c_enq / ninf, c_deq / ninf, c_dq / ninf, host, c_wait / ninf,
		!strcmp(opt.mode, "load") ? opt.rate : 0.0, !strcmp(opt.mode, "load") ? opt.timeout_us : 0.0,
		inferences ? (double)padded / inferences : 0.0, err, hz,
		minfo.io_layout == RTE_ML_IO_LAYOUT_PACKED ? "packed" : "split", inp_qsize, out_qsize, ghz,
		(double)(c_q + c_enq + c_deq + c_dq) / (double)(real_inf ? real_inf : 1) / hz * 1e9);
	fclose(o);
	printf("%s %s b=%u D=%u: %.0f inf/s, p50 %.1f us, p99 %.1f us, host %.0f cyc/inf, err %.3g\n",
	       opt.label, opt.mode, batch, nslots, real_inf / wall, pct(0.5), pct(0.99), host, err);

	rte_ml_model_stop(dev, mid); rte_ml_model_unload(dev, mid); rte_ml_dev_stop(dev); rte_ml_dev_close(dev);
	rte_eal_cleanup();
	return 0;
}
