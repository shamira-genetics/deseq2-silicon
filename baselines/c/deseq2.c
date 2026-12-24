#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MIN_DISP 1e-8
#define MIN_MU 0.5
#define MIN_PRIOR_VAR 0.25
#define INV_LN2 1.44269504088896340736
#define INV_SQRT2 0.70710678118654752440
#define GOLDEN_PHI 0.61803398874989484820
#define GOLDEN_ITERS 28
#define MAGIC_LEN 8

static const char EXPECTED_MAGIC[MAGIC_LEN] = {'C', '2', 'S', 'D', 'E', 'Q', '0', '1'};

typedef struct {
    size_t idx;
    double val;
} IndexedDouble;

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static int cmp_indexed_pval_asc(const void *a, const void *b) {
    const IndexedDouble *ia = (const IndexedDouble *)a;
    const IndexedDouble *ib = (const IndexedDouble *)b;
    if (ia->val < ib->val) {
        return -1;
    }
    if (ia->val > ib->val) {
        return 1;
    }
    return (ia->idx > ib->idx) - (ia->idx < ib->idx);
}

static int cmp_indexed_absstat_desc(const void *a, const void *b) {
    const IndexedDouble *ia = (const IndexedDouble *)a;
    const IndexedDouble *ib = (const IndexedDouble *)b;
    if (ia->val > ib->val) {
        return -1;
    }
    if (ia->val < ib->val) {
        return 1;
    }
    return (ia->idx > ib->idx) - (ia->idx < ib->idx);
}

static double median_inplace(double *arr, size_t n) {
    if (n == 0) {
        return NAN;
    }
    qsort(arr, n, sizeof(double), cmp_double);
    if ((n & 1U) == 1U) {
        return arr[n / 2];
    }
    return 0.5 * (arr[n / 2 - 1] + arr[n / 2]);
}

static double trigamma(double x) {
    double acc = 0.0;
    while (x < 10.0) {
        acc += 1.0 / (x * x);
        x += 1.0;
    }
    double r = 1.0 / x;
    double r2 = r * r;
    double series = r + 0.5 * r2 +
                    r2 * r * (1.0 / 6.0 - r2 * (1.0 / 30.0 - r2 * (1.0 / 42.0 - r2 * (1.0 / 30.0 - r2 * (5.0 / 66.0)))));
    return acc + series;
}

static double nb_nll_sum(const uint32_t *k_row, const double *mu_row, size_t m, double alpha) {
    double inv_a = 1.0 / alpha;
    double lg_inv_a = lgamma(inv_a);
    double nll = 0.0;
    for (size_t j = 0; j < m; ++j) {
        double k = (double)k_row[j];
        double mu = mu_row[j];
        double a_mu = alpha * mu;
        nll -= lgamma(k + inv_a) - lg_inv_a - lgamma(k + 1.0);
        nll += (inv_a + k) * log1p(a_mu);
        if (k > 0.0) {
            nll -= k * log(a_mu);
        }
    }
    return nll;
}

static void fit_nb_glm_2col(
    const uint32_t *k_row,
    const double *sf,
    const double *x_mat,
    size_t m,
    double alpha,
    double *beta0_out,
    double *beta1_out,
    double *mu_out,
    double *se1_out
) {
    /* Initialize beta using OLS on log(k / sf + 0.1) matching Love et al. (2014) / PyDESeq2. */
    double s00 = 0.0, s01 = 0.0, s11 = 0.0;
    double r0 = 0.0, r1 = 0.0;
    for (size_t j = 0; j < m; ++j) {
        double x0 = x_mat[2 * j];
        double x1 = x_mat[2 * j + 1];
        double y = log((double)k_row[j] / sf[j] + 0.1);
        s00 += x0 * x0;
        s01 += x0 * x1;
        s11 += x1 * x1;
        r0 += x0 * y;
        r1 += x1 * y;
    }
    double det = s00 * s11 - s01 * s01;
    double b0 = 0.0, b1 = 0.0;
    if (fabs(det) > 1e-24) {
        b0 = (s11 * r0 - s01 * r1) / det;
        b1 = (-s01 * r0 + s00 * r1) / det;
    }

    double ridge = 1e-6;
    double dev = 1000.0;
    double dev_ratio = 1.0;
    double mu_work[64];
    double *mu_cur = (m <= 64) ? mu_work : (double *)malloc(m * sizeof(double));
    if (!mu_cur) {
        return;
    }

    for (size_t j = 0; j < m; ++j) {
        double eta = b0 * x_mat[2 * j] + b1 * x_mat[2 * j + 1];
        if (eta > 30.0) {
            eta = 30.0;
        } else if (eta < -30.0) {
            eta = -30.0;
        }
        double mu = sf[j] * exp(eta);
        mu_cur[j] = (mu < MIN_MU) ? MIN_MU : mu;
    }

    for (int iter = 0; iter < 100 && dev_ratio > 1e-8; ++iter) {
        double a00 = ridge, a01 = 0.0, a11 = ridge;
        double rhs0 = 0.0, rhs1 = 0.0;
        for (size_t j = 0; j < m; ++j) {
            double x0 = x_mat[2 * j];
            double x1 = x_mat[2 * j + 1];
            double mu = mu_cur[j];
            double w = mu / (1.0 + alpha * mu);
            double z = log(mu / sf[j]) + ((double)k_row[j] - mu) / mu;
            a00 += w * x0 * x0;
            a01 += w * x0 * x1;
            a11 += w * x1 * x1;
            rhs0 += w * x0 * z;
            rhs1 += w * x1 * z;
        }
        double idet = a00 * a11 - a01 * a01;
        if (idet <= 1e-30 || !isfinite(idet)) {
            break;
        }
        double nb0 = (a11 * rhs0 - a01 * rhs1) / idet;
        double nb1 = (-a01 * rhs0 + a00 * rhs1) / idet;
        if (fabs(nb0) > 30.0 || fabs(nb1) > 30.0 || !isfinite(nb0) || !isfinite(nb1)) {
            break;
        }
        b0 = nb0;
        b1 = nb1;
        for (size_t j = 0; j < m; ++j) {
            double eta = b0 * x_mat[2 * j] + b1 * x_mat[2 * j + 1];
            double mu = sf[j] * exp(eta);
            mu_cur[j] = (mu < MIN_MU) ? MIN_MU : mu;
        }
        double old_dev = dev;
        dev = -2.0 * nb_nll_sum(k_row, mu_cur, m, alpha);
        dev_ratio = fabs(dev - old_dev) / (fabs(dev) + 0.1);
    }

    double f00 = ridge, f01 = 0.0, f11 = ridge;
    for (size_t j = 0; j < m; ++j) {
        double x0 = x_mat[2 * j];
        double x1 = x_mat[2 * j + 1];
        double mu = mu_cur[j];
        if (mu_out != NULL) {
            double eta = b0 * x0 + b1 * x1;
            double mu_raw = sf[j] * exp(eta);
            mu_out[j] = (mu_raw < MIN_MU) ? MIN_MU : mu_raw;
        }
        double w = mu / (1.0 + alpha * mu);
        f00 += w * x0 * x0;
        f01 += w * x0 * x1;
        f11 += w * x1 * x1;
    }

    double se1 = NAN;
    double fdet = f00 * f11 - f01 * f01;
    if (fdet > 1e-30 && isfinite(fdet)) {
        double var1 = f00 / fdet;
        if (var1 > 0.0 && isfinite(var1)) {
            se1 = sqrt(var1);
        }
    }
    if (beta0_out != NULL) {
        *beta0_out = b0;
    }
    if (beta1_out != NULL) {
        *beta1_out = b1;
    }
    if (se1_out != NULL) {
        *se1_out = se1;
    }
    if (mu_cur != mu_work) {
        free(mu_cur);
    }
}

static double cox_reid_apl(
    double log_alpha,
    const uint32_t *k_row,
    const double *mu_row,
    const double *x_mat,
    size_t m,
    double prior_log_disp,
    double prior_var,
    int use_prior
) {
    double alpha = exp(log_alpha);
    double inv_a = 1.0 / alpha;
    double lg_inv_a = lgamma(inv_a);
    double ll = 0.0;
    double f00 = 0.0, f01 = 0.0, f11 = 0.0;

    for (size_t j = 0; j < m; ++j) {
        double k = (double)k_row[j];
        double mu = mu_row[j] > MIN_MU ? mu_row[j] : MIN_MU;
        double a_mu = alpha * mu;
        ll += lgamma(k + inv_a) - lg_inv_a - (k + inv_a) * log1p(a_mu) + k * log(a_mu);
        double w = mu / (1.0 + a_mu);
        double x0 = x_mat[2 * j];
        double x1 = x_mat[2 * j + 1];
        f00 += w * x0 * x0;
        f01 += w * x0 * x1;
        f11 += w * x1 * x1;
    }

    double det = f00 * f11 - f01 * f01;
    if (det > 1e-30 && isfinite(det)) {
        ll -= 0.5 * log(det);
    } else {
        ll -= 1e6;
    }

    if (use_prior) {
        double d = log_alpha - prior_log_disp;
        ll -= 0.5 * (d * d) / prior_var;
    }
    return ll;
}

static double maximize_log_disp_golden(
    double lo,
    double hi,
    const uint32_t *k_row,
    const double *mu_row,
    const double *x_mat,
    size_t m,
    double prior_log_disp,
    double prior_var,
    int use_prior
) {
    double a = lo;
    double b = hi;
    double c = b - GOLDEN_PHI * (b - a);
    double d = a + GOLDEN_PHI * (b - a);
    double fc = cox_reid_apl(c, k_row, mu_row, x_mat, m, prior_log_disp, prior_var, use_prior);
    double fd = cox_reid_apl(d, k_row, mu_row, x_mat, m, prior_log_disp, prior_var, use_prior);

    for (int i = 0; i < GOLDEN_ITERS; ++i) {
        if (fc < fd) {
            a = c;
            c = d;
            fc = fd;
            d = a + GOLDEN_PHI * (b - a);
            fd = cox_reid_apl(d, k_row, mu_row, x_mat, m, prior_log_disp, prior_var, use_prior);
        } else {
            b = d;
            d = c;
            fd = fc;
            c = b - GOLDEN_PHI * (b - a);
            fc = cox_reid_apl(c, k_row, mu_row, x_mat, m, prior_log_disp, prior_var, use_prior);
        }
    }
    return exp(0.5 * (a + b));
}

static void fit_gamma_trend(
    const double *base_mean,
    const double *disp_mle,
    size_t g_count,
    double *a0_out,
    double *a1_out
) {
    double a0 = 0.1;
    double a1 = 1.0;
    double min_y = 100.0 * MIN_DISP;

    for (int outer = 0; outer < 10; ++outer) {
        double prev_a0 = a0;
        double prev_a1 = a1;
        for (int iter = 0; iter < 30; ++iter) {
            double s00 = 0.0, s01 = 0.0, s11 = 0.0;
            double r0 = 0.0, r1 = 0.0;
            size_t used = 0;
            for (size_t g = 0; g < g_count; ++g) {
                double bm = base_mean[g];
                double y = disp_mle[g];
                if (bm <= 0.0 || y <= min_y || !isfinite(y)) {
                    continue;
                }
                double inv_bm = 1.0 / bm;
                double mu = a0 + a1 * inv_bm;
                if (mu <= 1e-12 || !isfinite(mu)) {
                    mu = 1e-12;
                }
                /* Gamma IRLS with identity link: w = 1 / mu^2, z = y. */
                double w = 1.0 / (mu * mu);
                /* Match DESeq2 outlier guard: drop extreme ratios relative to current fit on outer > 0. */
                if (outer > 0 && (y / mu) > 10.0) {
                    continue;
                }
                s00 += w;
                s01 += w * inv_bm;
                s11 += w * inv_bm * inv_bm;
                r0 += w * y;
                r1 += w * inv_bm * y;
                used++;
            }
            if (used < 2) {
                break;
            }
            double det = s00 * s11 - s01 * s01;
            if (det <= 1e-30 || !isfinite(det)) {
                break;
            }
            double na0 = (s11 * r0 - s01 * r1) / det;
            double na1 = (-s01 * r0 + s00 * r1) / det;
            if (!isfinite(na0) || !isfinite(na1)) {
                break;
            }
            if (na0 <= 1e-8) {
                na0 = 1e-8;
            }
            if (na1 <= 1e-8) {
                na1 = 1e-8;
            }
            double delta = fabs(na0 - a0) / (fabs(a0) + 1e-12) + fabs(na1 - a1) / (fabs(a1) + 1e-12);
            a0 = na0;
            a1 = na1;
            if (delta < 1e-9) {
                break;
            }
        }
        if (fabs(a0 - prev_a0) / (fabs(prev_a0) + 1e-12) + fabs(a1 - prev_a1) / (fabs(prev_a1) + 1e-12) < 1e-7) {
            break;
        }
    }

    *a0_out = a0;
    *a1_out = a1;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "Usage: %s <input.bin> [output_g6_f64.bin]\n", argv[0]);
        return 1;
    }

    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        fprintf(stderr, "Error: cannot open input file %s\n", argv[1]);
        return 2;
    }

    char magic[MAGIC_LEN];
    uint64_t g_u64 = 0, m_u64 = 0, p_u64 = 0;
    if (fread(magic, 1, MAGIC_LEN, fp) != MAGIC_LEN ||
        memcmp(magic, EXPECTED_MAGIC, MAGIC_LEN) != 0 ||
        fread(&g_u64, sizeof(uint64_t), 1, fp) != 1 ||
        fread(&m_u64, sizeof(uint64_t), 1, fp) != 1 ||
        fread(&p_u64, sizeof(uint64_t), 1, fp) != 1) {
        fprintf(stderr, "Error: invalid C2SDEQ01 header\n");
        fclose(fp);
        return 3;
    }

    if (p_u64 != 2 || g_u64 == 0 || m_u64 < 3) {
        fprintf(stderr, "Error: unsupported dimensions G=%llu M=%llu P=%llu\n",
                (unsigned long long)g_u64,
                (unsigned long long)m_u64,
                (unsigned long long)p_u64);
        fclose(fp);
        return 4;
    }

    size_t G = (size_t)g_u64;
    size_t M = (size_t)m_u64;
    size_t P = (size_t)p_u64;
    double max_disp = fmax(10.0, (double)M);
    double log_disp_min = log(MIN_DISP);
    double log_disp_max = log(max_disp);

    double *x_mat = (double *)malloc(M * P * sizeof(double));
    uint32_t *counts = (uint32_t *)malloc(G * M * sizeof(uint32_t));
    if (!x_mat || !counts) {
        fprintf(stderr, "Error: allocation failed\n");
        free(x_mat);
        free(counts);
        fclose(fp);
        return 5;
    }

    if (fread(x_mat, sizeof(double), M * P, fp) != M * P ||
        fread(counts, sizeof(uint32_t), G * M, fp) != G * M) {
        fprintf(stderr, "Error: truncated input file\n");
        free(x_mat);
        free(counts);
        fclose(fp);
        return 6;
    }
    fclose(fp);

    double *sf = (double *)calloc(M, sizeof(double));
    double *log_gmean = (double *)malloc(G * sizeof(double));
    unsigned char *valid_sf = (unsigned char *)calloc(G, 1);
    double *ratios = (double *)malloc(G * sizeof(double));

    double *base_mean = (double *)calloc(G, sizeof(double));
    double *mu_buf = (double *)malloc(M * sizeof(double));
    double *disp_mle = (double *)malloc(G * sizeof(double));
    double *disp_fit = (double *)malloc(G * sizeof(double));
    double *disp_final = (double *)malloc(G * sizeof(double));

    double *lfc = (double *)malloc(G * sizeof(double));
    double *lfc_se = (double *)malloc(G * sizeof(double));
    double *stat = (double *)malloc(G * sizeof(double));
    double *pval = (double *)malloc(G * sizeof(double));
    double *padj = (double *)malloc(G * sizeof(double));

    double *resids = (double *)malloc(G * sizeof(double));
    double *abs_resids = (double *)malloc(G * sizeof(double));
    IndexedDouble *pval_order = (IndexedDouble *)malloc(G * sizeof(IndexedDouble));
    IndexedDouble *top_order = (IndexedDouble *)malloc(G * sizeof(IndexedDouble));

    if (!sf || !log_gmean || !valid_sf || !ratios || !base_mean || !mu_buf ||
        !disp_mle || !disp_fit || !disp_final || !lfc || !lfc_se || !stat ||
        !pval || !padj || !resids || !abs_resids || !pval_order || !top_order) {
        fprintf(stderr, "Error: workspace allocation failed\n");
        return 7;
    }

    /* Stage 1: Median-of-ratios size factors */
    for (size_t g = 0; g < G; ++g) {
        const uint32_t *row = counts + g * M;
        int all_pos = 1;
        double sum_log = 0.0;
        for (size_t j = 0; j < M; ++j) {
            if (row[j] == 0) {
                all_pos = 0;
                break;
            }
            sum_log += log((double)row[j]);
        }
        if (all_pos) {
            valid_sf[g] = 1;
            log_gmean[g] = sum_log / (double)M;
        }
    }

    for (size_t j = 0; j < M; ++j) {
        size_t n_valid = 0;
        for (size_t g = 0; g < G; ++g) {
            if (valid_sf[g]) {
                ratios[n_valid++] = log((double)counts[g * M + j]) - log_gmean[g];
            }
        }
        sf[j] = (n_valid > 0) ? exp(median_inplace(ratios, n_valid)) : 1.0;
    }

    for (size_t g = 0; g < G; ++g) {
        const uint32_t *row = counts + g * M;
        double sum_norm = 0.0;
        for (size_t j = 0; j < M; ++j) {
            sum_norm += (double)row[j] / sf[j];
        }
        base_mean[g] = sum_norm / (double)M;
    }

    /* Stage 2 & 3: Initial 2x2 NB-GLM IRLS + Cox-Reid APL dispersion MLE */
    for (size_t g = 0; g < G; ++g) {
        const uint32_t *row = counts + g * M;
        if (base_mean[g] <= 0.0) {
            disp_mle[g] = NAN;
            continue;
        }
        /* Moment-based rough dispersion initialization */
        double var_sum = 0.0;
        for (size_t j = 0; j < M; ++j) {
            double d = (double)row[j] / sf[j] - base_mean[g];
            var_sum += d * d;
        }
        double var_norm = var_sum / (double)(M - 1);
        double rough_alpha = (var_norm - base_mean[g]) / (base_mean[g] * base_mean[g]);
        if (rough_alpha < MIN_DISP) {
            rough_alpha = 0.1;
        } else if (rough_alpha > max_disp) {
            rough_alpha = max_disp;
        }

        fit_nb_glm_2col(row, sf, x_mat, M, rough_alpha, NULL, NULL, mu_buf, NULL);
        disp_mle[g] = maximize_log_disp_golden(
            log_disp_min, log_disp_max, row, mu_buf, x_mat, M, 0.0, 1.0, 0
        );
        /* Refine mu with MLE dispersion and re-optimize once for tighter parity with DESeq2 */
        fit_nb_glm_2col(row, sf, x_mat, M, disp_mle[g], NULL, NULL, mu_buf, NULL);
        disp_mle[g] = maximize_log_disp_golden(
            log_disp_min, log_disp_max, row, mu_buf, x_mat, M, 0.0, 1.0, 0
        );
    }

    /* Stage 4: Gamma-IRLS parametric trend a0 + a1 / baseMean */
    double trend_a0 = 0.1, trend_a1 = 1.0;
    fit_gamma_trend(base_mean, disp_mle, G, &trend_a0, &trend_a1);

    /* Stage 5: MAD + exact trigamma prior variance + MAP shrinkage with 2-SD outlier guard */
    double min_y = 100.0 * MIN_DISP;
    size_t n_resid = 0;
    for (size_t g = 0; g < G; ++g) {
        if (base_mean[g] > 0.0) {
            double df = trend_a0 + trend_a1 / base_mean[g];
            if (df < MIN_DISP) {
                df = MIN_DISP;
            }
            disp_fit[g] = df;
            if (isfinite(disp_mle[g]) && disp_mle[g] > min_y) {
                resids[n_resid++] = log(disp_mle[g]) - log(df);
            }
        } else {
            disp_fit[g] = NAN;
        }
    }

    double var_log_disp = MIN_PRIOR_VAR;
    double prior_var = MIN_PRIOR_VAR;
    if (n_resid > 0) {
        double med_r = median_inplace(resids, n_resid);
        for (size_t i = 0; i < n_resid; ++i) {
            abs_resids[i] = fabs(resids[i] - med_r);
        }
        double mad_r = 1.4826 * median_inplace(abs_resids, n_resid);
        var_log_disp = mad_r * mad_r;
        double exp_var = trigamma(0.5 * (double)(M - P));
        prior_var = fmax(var_log_disp - exp_var, MIN_PRIOR_VAR);
    }

    double outlier_shift = 2.0 * sqrt(var_log_disp);
    for (size_t g = 0; g < G; ++g) {
        const uint32_t *row = counts + g * M;
        if (base_mean[g] <= 0.0 || !isfinite(disp_mle[g])) {
            disp_final[g] = NAN;
            continue;
        }
        double log_fit = log(disp_fit[g]);
        double log_mle = log(disp_mle[g]);
        if (log_mle > log_fit + outlier_shift) {
            disp_final[g] = disp_mle[g];
        } else {
            fit_nb_glm_2col(row, sf, x_mat, M, disp_mle[g], NULL, NULL, mu_buf, NULL);
            disp_final[g] = maximize_log_disp_golden(
                log_disp_min, log_disp_max, row, mu_buf, x_mat, M, log_fit, prior_var, 1
            );
        }
    }

    /* Stage 6: Final NB-GLM IRLS, Wald SE/stat, p-value, BH FDR */
    size_t n_valid_pval = 0;
    size_t n_valid_top = 0;
    for (size_t g = 0; g < G; ++g) {
        if (base_mean[g] <= 0.0 || !isfinite(disp_final[g])) {
            lfc[g] = NAN;
            lfc_se[g] = NAN;
            stat[g] = NAN;
            pval[g] = NAN;
            padj[g] = NAN;
            continue;
        }
        double b0 = 0.0, b1 = 0.0, se1 = NAN;
        fit_nb_glm_2col(counts + g * M, sf, x_mat, M, disp_final[g], &b0, &b1, NULL, &se1);
        (void)b0;
        if (isfinite(se1) && se1 > 0.0) {
            double z = b1 / se1;
            lfc[g] = b1 * INV_LN2;
            lfc_se[g] = se1 * INV_LN2;
            stat[g] = z;
            pval[g] = erfc(fabs(z) * INV_SQRT2);
            pval_order[n_valid_pval].idx = g;
            pval_order[n_valid_pval].val = pval[g];
            n_valid_pval++;
            top_order[n_valid_top].idx = g;
            top_order[n_valid_top].val = fabs(z);
            n_valid_top++;
        } else {
            lfc[g] = NAN;
            lfc_se[g] = NAN;
            stat[g] = NAN;
            pval[g] = NAN;
            padj[g] = NAN;
        }
    }

    if (n_valid_pval > 0) {
        qsort(pval_order, n_valid_pval, sizeof(IndexedDouble), cmp_indexed_pval_asc);
        double running_min = 1.0;
        for (size_t rank = n_valid_pval; rank > 0; --rank) {
            size_t pos = rank - 1;
            double adjusted = pval_order[pos].val * ((double)n_valid_pval / (double)rank);
            if (adjusted < running_min) {
                running_min = adjusted;
            }
            padj[pval_order[pos].idx] = (running_min > 1.0) ? 1.0 : running_min;
        }
    }

    if (argc == 3) {
        FILE *ofp = fopen(argv[2], "wb");
        if (!ofp) {
            fprintf(stderr, "Error: cannot open output file %s\n", argv[2]);
            return 8;
        }
        double *row_out = (double *)malloc(6 * sizeof(double));
        if (!row_out) {
            fclose(ofp);
            return 9;
        }
        for (size_t g = 0; g < G; ++g) {
            row_out[0] = base_mean[g];
            row_out[1] = lfc[g];
            row_out[2] = lfc_se[g];
            row_out[3] = stat[g];
            row_out[4] = pval[g];
            row_out[5] = padj[g];
            if (fwrite(row_out, sizeof(double), 6, ofp) != 6) {
                fprintf(stderr, "Error: write failed\n");
                free(row_out);
                fclose(ofp);
                return 10;
            }
        }
        free(row_out);
        fclose(ofp);
    }

    size_t n_sig = 0, n_up = 0, n_down = 0;
    for (size_t g = 0; g < G; ++g) {
        if (isfinite(padj[g]) && padj[g] < 0.05) {
            n_sig++;
            if (lfc[g] > 1.0) {
                n_up++;
            } else if (lfc[g] < -1.0) {
                n_down++;
            }
        }
    }

    printf("N_GENES=%zu\n", G);
    printf("N_SAMPLES=%zu\n", M);
    for (size_t j = 0; j < M; ++j) {
        printf("SIZE_FACTOR_%zu=%.12f\n", j, sf[j]);
    }
    printf("TREND_A0=%.12f\n", trend_a0);
    printf("TREND_A1=%.12f\n", trend_a1);
    printf("PRIOR_VAR=%.12f\n", prior_var);
    printf("N_SIG_PADJ05=%zu\n", n_sig);
    printf("N_UP_LFC1=%zu\n", n_up);
    printf("N_DOWN_LFC1=%zu\n", n_down);

    if (n_valid_top > 0) {
        qsort(top_order, n_valid_top, sizeof(IndexedDouble), cmp_indexed_absstat_desc);
        size_t n_top = n_valid_top < 5 ? n_valid_top : 5;
        for (size_t i = 0; i < n_top; ++i) {
            size_t idx = top_order[i].idx;
            printf("TOP%zu_IDX=%zu\n", i, idx);
            printf("TOP%zu_LFC=%.9f\n", i, lfc[idx]);
            printf("TOP%zu_STAT=%.9f\n", i, stat[idx]);
            printf("TOP%zu_PADJ=%.6e\n", i, padj[idx]);
        }
    }

    free(top_order);
    free(pval_order);
    free(abs_resids);
    free(resids);
    free(padj);
    free(pval);
    free(stat);
    free(lfc_se);
    free(lfc);
    free(disp_final);
    free(disp_fit);
    free(disp_mle);
    free(mu_buf);
    free(base_mean);
    free(ratios);
    free(valid_sf);
    free(log_gmean);
    free(sf);
    free(counts);
    free(x_mat);
    return 0;
}
