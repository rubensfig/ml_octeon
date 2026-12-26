/* neonbench: Track A ARM baseline in plain C (A3). The same models as the ML engine, written as loops that gcc
 * vectorises with NEON (-O3 -mcpu=neoverse-n2), with no framework in between. This is what inference costs when it
 * stays on the ARM inside the DPDK worker, measured the same way as mlbench (time x core clock = cycles).
 *
 *   lucid  n x 11 input -> Conv2d(1,k,(3,11)) -> ReLU -> max over time -> Linear(k,1)
 *   mlp    13 counters  -> Linear(13,w) -> ReLU -> Linear(w,w) -> ReLU -> Linear(w,5)
 *   cnn1d  3 x 8 input  -> Conv(3,16,3,pad 1) -> ReLU -> Conv(16,32,3,pad 1) -> ReLU -> mean -> Linear(32,5)
 *
 * Weights: weights/<name>.f32 from gen_sweep.py (state_dict tensors in order, raw fp32, PyTorch layouts).
 * Parity: the first batch is checked against ref/<model>.f32 (the fp32 ONNX output).
 *
 *   ./neonbench --family lucid --n 10 --k 64 --weights weights/lucid_n10_k64.f32 --input inputs/lucid_n10.f32 \
 *               --ref ref/lucid_n10_k64_b01.f32 --batch 1 --label lucid_n10_k64_b01 --csv results/neon.csv
 *   options: --secs S (default 2)  --core C (pin, default none)  --ghz G (core clock; default from sysfs, else
 *            measured with a dependent-add chain)
 *   ./neonbench --clock    prints the measured core clock and exits
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXK 256
#define MAXW 512
#define MAX_LAT (1u << 22)

static struct {
	const char *family, *weights, *input, *ref, *label, *csv;
	int n, k, w, batch, core; double secs, ghz;
} o = { .label = "", .csv = "neon.csv", .batch = 1, .core = -1, .secs = 2, .ghz = 0, .k = 0, .w = 0, .n = 0 };

static void die(const char *m) { fprintf(stderr, "neonbench: %s (%s)\n", m, strerror(errno)); exit(1); }

static float *load(const char *p, size_t *n)
{
	FILE *f = fopen(p, "rb"); if (!f) die(p);
	fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
	float *b = aligned_alloc(64, ((size_t)sz + 63) & ~(size_t)63);
	if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) die("read");
	fclose(f); *n = (size_t)sz / sizeof(float); return b;
}

static int cmpd(const void *p, const void *q) { double x = *(const double *)p, y = *(const double *)q; return (x > y) - (x < y); }

static inline uint64_t now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec; }

/* Core clock from a chain of dependent register adds (x = x + x): each needs the previous result and takes one cycle
 * on Neoverse N2 and on x86, so the chain runs at one add per cycle; loop counter and branch run alongside.
 * (Not x = x + 1: recent x86 cores fold immediate adds in the renamer and run such chains faster than 1/cycle.) */
__attribute__((noinline)) static double measure_ghz(void)
{
	uint64_t x = 1, best = UINT64_MAX; const uint64_t iters = 20000000;      /* x 16 adds = 320 M cycles */
	for (int rep = 0; rep < 3; rep++) {
		uint64_t t0 = now_ns();
		for (uint64_t i = 0; i < iters; i++) {
#if defined(__aarch64__)
#define A1 "add %0, %0, %0\n\t"
#else
#define A1 "add %0, %0\n\t"
#endif
			__asm__ volatile(A1 A1 A1 A1 A1 A1 A1 A1 A1 A1 A1 A1 A1 A1 A1 A1 : "+r"(x));
		}
		uint64_t dt = now_ns() - t0; if (dt < best) best = dt;
	}
	return (double)(iters * 16) / (double)best;                              /* adds per ns = GHz */
}

static double core_ghz(void)
{
	if (o.ghz > 0) return o.ghz;
	const char *fs[] = { "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_cur_freq",
			     "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
			     "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq" };
	char path[128];
	for (unsigned i = 0; i < 3; i++) {
		const char *f = fs[i];
		if (o.core >= 0) { snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/%s", o.core, strstr(fs[i], "cpufreq")); f = path; }
		FILE *h = fopen(f, "r"); long khz;
		if (h && fscanf(h, "%ld", &khz) == 1 && khz > 0) { fclose(h); return khz / 1e6; }
		if (h) fclose(h);
	}
	return measure_ghz();   /* cpufreq not exposed (as on the CN106XX board): measure it */
}

/* ---------------- models (one sample; batch = loop) ---------------- */
/* dot product: NEON intrinsics on arm64 (4 accumulators x 4 lanes, fused multiply-add), else 8 partial sums that
 * gcc's SLP vectoriser turns into SSE/AVX. A plain float loop would stay scalar: without -ffast-math gcc may not
 * reorder a floating-point sum. */
#if defined(__aarch64__)
#include <arm_neon.h>
static inline float dot(const float *restrict a, const float *restrict b, int n)
{
	float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0; int i = 0;
	for (; i + 16 <= n; i += 16) {
		s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
		s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
		s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
		s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
	}
	for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
	float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
	for (; i < n; i++) s += a[i] * b[i];
	return s;
}
#define IMPL "neon"
#else
static inline float dot(const float *restrict a, const float *restrict b, int n)
{
	float p[8] = {0}; int i = 0;
	for (; i + 8 <= n; i += 8)
		for (int j = 0; j < 8; j++) p[j] += a[i + j] * b[i + j];
	float s = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
	for (; i < n; i++) s += a[i] * b[i];
	return s;
}
#define IMPL "c"
#endif

/* lucid: conv weight [k][1][3][11]; at load it is transposed to WT[33][k] so each time step updates all k filter
 * outputs with element-wise multiply-adds (vectorised over k, no horizontal sums), and the running max over time is
 * element-wise too. Input rows t..t+2 are 33 contiguous floats. */
static const float *Lw, *Lb, *Lfw, *Lfb; static float *LWT;
static void lucid_dot(const float *restrict x, float *restrict y)   /* small k: one 33-long dot per filter and time step */
{
	const int T = o.n - 2, K = o.k; float m[MAXK];
	for (int c = 0; c < K; c++) {
		const float *w = Lw + c * 33; float best = -INFINITY;
		for (int t = 0; t < T; t++) { float v = dot(x + t * 11, w, 33); best = v > best ? v : best; }
		best += Lb[c]; m[c] = best > 0.f ? best : 0.f;
	}
	y[0] = Lfb[0] + dot(Lfw, m, K);
}
static void lucid(const float *restrict x, float *restrict y)
{
	const int T = o.n - 2, K = o.k;
	float best[MAXK] __attribute__((aligned(64))), acc[MAXK] __attribute__((aligned(64)));
	for (int c = 0; c < K; c++) best[c] = -INFINITY;
	for (int t = 0; t < T; t++) {
		const float *xt = x + t * 11;
		for (int c = 0; c < K; c++) acc[c] = 0.f;
		for (int j = 0; j < 33; j++) {
			const float xv = xt[j]; const float *restrict wj = LWT + j * K;
			for (int c = 0; c < K; c++) acc[c] += wj[c] * xv;
		}
		for (int c = 0; c < K; c++) best[c] = acc[c] > best[c] ? acc[c] : best[c];
	}
	for (int c = 0; c < K; c++) { float v = best[c] + Lb[c]; best[c] = v > 0.f ? v : 0.f; } /* max(relu(a+b)) = relu(max(a)+b) */
	y[0] = Lfb[0] + dot(Lfw, best, K);
}

/* mlp: Linear weight [out][in], rows contiguous */
static const float *M1w, *M1b, *M2w, *M2b, *M3w, *M3b;
static void mlp(const float *restrict x, float *restrict y)
{
	const int W = o.w; float h1[MAXW], h2[MAXW];
	for (int j = 0; j < W; j++) { float v = M1b[j] + dot(M1w + j * 13, x, 13); h1[j] = v > 0.f ? v : 0.f; }
	for (int j = 0; j < W; j++) { float v = M2b[j] + dot(M2w + j * W, h1, W); h2[j] = v > 0.f ? v : 0.f; }
	for (int j = 0; j < 5; j++) y[j] = M3b[j] + dot(M3w + j * W, h2, W);
}

/* cnn1d: input [3][1][8]; conv weights [out][in][1][3], padding 1 along the 8 positions */
static const float *C1w, *C1b, *C2w, *C2b, *Cfw, *Cfb;
static void cnn1d(const float *restrict x, float *restrict y)
{
	float h1[16][10] = {{0}}, h2[32];
	for (int c = 0; c < 16; c++)
		for (int t = 0; t < 8; t++) {
			float v = C1b[c];
			for (int i = 0; i < 3; i++)
				for (int d = 0; d < 3; d++) { int p = t + d - 1; if (p >= 0 && p < 8) v += C1w[(c * 3 + i) * 3 + d] * x[i * 8 + p]; }
			h1[c][t + 1] = v > 0.f ? v : 0.f;   /* h1 stored with one zero on each side */
		}
	for (int c = 0; c < 32; c++) {
		float s = 0.f;
		for (int t = 0; t < 8; t++) {
			float v = C2b[c];
			for (int i = 0; i < 16; i++) { const float *w = C2w + (c * 16 + i) * 3; v += w[0] * h1[i][t] + w[1] * h1[i][t + 1] + w[2] * h1[i][t + 2]; }
			s += v > 0.f ? v : 0.f;
		}
		h2[c] = s / 8.f;
	}
	for (int j = 0; j < 5; j++) y[j] = Cfb[j] + dot(Cfw + j * 32, h2, 32);
}

int main(int argc, char **argv)
{
	if (argc == 2 && !strcmp(argv[1], "--clock")) { printf("core clock %.3f GHz (dependent-add chain)\n", measure_ghz()); return 0; }
	for (int i = 1; i < argc; i++) {
		const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
		if (!v) { fprintf(stderr, "neonbench: %s needs a value\n", a); return 2; }
		if (!strcmp(a, "--family")) o.family = v; else if (!strcmp(a, "--weights")) o.weights = v;
		else if (!strcmp(a, "--input")) o.input = v; else if (!strcmp(a, "--ref")) o.ref = v;
		else if (!strcmp(a, "--label")) o.label = v; else if (!strcmp(a, "--csv")) o.csv = v;
		else if (!strcmp(a, "--n")) o.n = atoi(v); else if (!strcmp(a, "--k")) o.k = atoi(v);
		else if (!strcmp(a, "--w")) o.w = atoi(v); else if (!strcmp(a, "--batch")) o.batch = atoi(v);
		else if (!strcmp(a, "--core")) o.core = atoi(v); else if (!strcmp(a, "--secs")) o.secs = atof(v);
		else if (!strcmp(a, "--ghz")) o.ghz = atof(v);
		else { fprintf(stderr, "neonbench: unknown option %s\n", a); return 2; }
		i++;
	}
	if (!o.family || !o.weights || !o.input) { fprintf(stderr, "neonbench: need --family --weights --input\n"); return 2; }
	if (o.core >= 0) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(o.core, &s); if (sched_setaffinity(0, sizeof s, &s)) perror("affinity"); }

	size_t nw, nx; float *W = load(o.weights, &nw), *X = load(o.input, &nx);
	void (*f)(const float *, float *); size_t need, in_el, out_el;
	if (!strcmp(o.family, "lucid")) {
		if (o.n < 3 || o.k < 1 || o.k > MAXK) { fprintf(stderr, "neonbench: lucid needs --n >= 3 and 1 <= --k <= %d\n", MAXK); return 2; }
		Lw = W; Lb = Lw + o.k * 33; Lfw = Lb + o.k; Lfb = Lfw + o.k; need = (size_t)o.k * 35 + 1;
		f = o.k >= 16 ? lucid : lucid_dot; in_el = (size_t)o.n * 11; out_el = 1;
		LWT = aligned_alloc(64, ((size_t)33 * o.k * sizeof(float) + 63) & ~(size_t)63);
		for (int c = 0; c < o.k; c++) for (int j = 0; j < 33; j++) LWT[j * o.k + c] = Lw[c * 33 + j];
	} else if (!strcmp(o.family, "mlp")) {
		if (o.w < 1 || o.w > MAXW) { fprintf(stderr, "neonbench: mlp needs 1 <= --w <= %d\n", MAXW); return 2; }
		M1w = W; M1b = M1w + o.w * 13; M2w = M1b + o.w; M2b = M2w + o.w * o.w; M3w = M2b + o.w; M3b = M3w + 5 * o.w;
		need = (size_t)o.w * 13 + o.w + (size_t)o.w * o.w + o.w + 5 * (size_t)o.w + 5; f = mlp; in_el = 13; out_el = 5;
	} else if (!strcmp(o.family, "cnn1d")) {
		C1w = W; C1b = C1w + 16 * 3 * 3; C2w = C1b + 16; C2b = C2w + 32 * 16 * 3; Cfw = C2b + 32; Cfb = Cfw + 5 * 32;
		need = 144 + 16 + 1536 + 32 + 160 + 5; f = cnn1d; in_el = 24; out_el = 5;
	} else { fprintf(stderr, "neonbench: family must be lucid, mlp or cnn1d\n"); return 2; }
	if (nw != need) { fprintf(stderr, "neonbench: %s holds %zu floats, %s needs %zu (wrong --n/--k/--w?)\n", o.weights, nw, o.family, need); return 1; }
	size_t ns = nx / in_el; if (ns < (size_t)o.batch) { fprintf(stderr, "neonbench: input has %zu samples < batch\n", ns); return 1; }

	const int B = o.batch; float *Y = calloc((size_t)B * out_el, sizeof(float));
	double err = -1;
	if (o.ref) {                                     /* parity on the first batch */
		for (int b = 0; b < B; b++) f(X + b * in_el, Y + b * out_el);
		size_t nr; float *R = load(o.ref, &nr); err = 0;
		if (nr != (size_t)B * out_el) { fprintf(stderr, "neonbench: ref has %zu values, expected %zu\n", nr, (size_t)B * out_el); return 1; }
		for (size_t i = 0; i < nr; i++) { double d = fabs((double)Y[i] - R[i]); if (d > err) err = d; }
		free(R);
	}

	/* timed loop: batches cycle over the input samples; per-call latency on every call */
	size_t nb = ns / B; if (nb > 4096) nb = 4096;
	double *lat = malloc(MAX_LAT * sizeof(double)); uint64_t nlat = 0, calls = 0; volatile float sink = 0;
	for (size_t w = 0; w < 64; w++) f(X + (w % ns) * in_el, Y);                         /* warm-up */
	struct timespec c0; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
	uint64_t t0 = now_ns(), tend = t0 + (uint64_t)(o.secs * 1e9), t = t0;
	while (t < tend) {
		const float *xb = X + (calls % nb) * B * in_el;
		uint64_t a = now_ns();
		for (int b = 0; b < B; b++) f(xb + b * in_el, Y + b * out_el);
		t = now_ns(); sink += Y[0];
		if (nlat < MAX_LAT) lat[nlat++] = (t - a) / 1e3;
		calls++;
	}
	struct timespec c1; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
	double wall = (t - t0) / 1e9, cpu = (c1.tv_sec - c0.tv_sec) + (c1.tv_nsec - c0.tv_nsec) / 1e9;
	uint64_t inf = calls * (uint64_t)B; double ghz = core_ghz();
	double ns_inf = cpu * 1e9 / (double)inf;          /* CPU time, like armbench; wall would include preemption */
	qsort(lat, nlat, sizeof(double), cmpd);
	double p50 = lat[nlat / 2], p99 = lat[(uint64_t)(nlat * 0.99)];

	FILE *h = fopen(o.csv, "a"); if (!h) die(o.csv);
	fseek(h, 0, SEEK_END);
	if (ftell(h) == 0) fprintf(h, "model,family,batch,inferences,wall_s,inf_per_s,ns_inf,arm_cyc_inf,lat_p50_us,lat_p99_us,max_abs_err,ghz,impl\n");
	fprintf(h, "%s,%s,%d,%llu,%.4f,%.1f,%.2f,%.1f,%.3f,%.3f,%.3g,%.3f," IMPL "\n", o.label, o.family, B, (unsigned long long)inf, wall,
		inf / wall, ns_inf, ghz > 0 ? ns_inf * ghz : 0.0, p50, p99, err, ghz);
	fclose(h);
	printf("%s %s b=%d: %.0f inf/s, %.1f ns/inf, %.0f cyc/inf%s, p50 %.2f us, p99 %.2f us, err %.3g\n", o.label, o.family, B,
	       inf / wall, ns_inf, ghz > 0 ? ns_inf * ghz : 0.0, ghz > 0 ? "" : " (core clock unknown: --ghz)", p50, p99, err);
	(void)sink;
	return 0;
}
