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
#define TREND_ITERS 10
#define FINAL_GLM_ITERS 10
#define MAGIC_LEN 8
#define MAX_DIM (1ULL << 55)

static const char EXPECTED_MAGIC[MAGIC_LEN] = {'C', '2', 'S', 'D', 'E', 'Q', '0', '1'};

typedef struct {
    size_t idx;
    double val;
    double abs_stat;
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
    if (ia->abs_stat > ib->abs_stat) {
        return -1;
    }
    if (ia->abs_stat < ib->abs_stat) {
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
    while (x < 8.0) {
        acc += 1.0 / (x * x);
        x += 1.0;
    }
    double r = 1.0 / x;
    double r2 = r * r;
    double r3 = r * r2;
    double r5 = r3 * r2;
    return acc + r + 0.5 * r2 + (1.0 / 6.0) * r3 - (1.0 / 30.0) * r5;
}

static inline void fill_mu_tmp(
    double m0_g,
    double m1_g,
    const double *sf,
    const double *x1,
    size_t m,
    double *mu_tmp,
    double *log_mu_tmp
) {
    for (size_t j = 0; j < m; ++j) {
        double mean_g = (x1[j] == 0.0) ? m0_g : m1_g;
        double mu = mean_g * sf[j];
        if (mu < MIN_MU) {
            mu = MIN_MU;
        }
        mu_tmp[j] = mu;
        log_mu_tmp[j] = log(mu);
    }
}

static inline double cox_reid_apl(
    double u,
    const uint32_t *k_row,
    const double *mu_tmp,
    const double *log_mu_tmp,
    const double *x1,
    size_t m,
    double log_tr,
    double inv_2prior_var,
    int use_prior
) {
    double alpha = exp(u);
    double inv_a = 1.0 / alpha;
    double lg_inv_a = lgamma(inv_a);
    double ll = 0.0;
    double w00 = 0.0, w01 = 0.0, w11 = 0.0;

    for (size_t j = 0; j < m; ++j) {
        double mu = mu_tmp[j];
        double one_plus_am = 1.0 + alpha * mu;
        double w = mu / one_plus_am;
        double x1_j = x1[j];
        w00 += w;
        w01 += w * x1_j;
        w11 += w * x1_j * x1_j;

        double log1pam = log(one_plus_am);
        ll -= inv_a * log1pam;

        uint32_t kj = k_row[j];
        if (kj != 0U) {
            double k = (double)kj;
            ll += (lgamma(k + inv_a) - lg_inv_a) + k * (u + log_mu_tmp[j] - log1pam);
        }
    }

    double det = w00 * w11 - w01 * w01;
    if (det < 1e-300) {
        det = 1e-300;
    }
    ll -= 0.5 * log(det);

    if (use_prior) {
        double d = u - log_tr;
        ll -= d * d * inv_2prior_var;
    }
    return ll;
}

static double maximize_log_disp_golden(
    double lo,
    double hi,
    const uint32_t *k_row,
    const double *mu_tmp,
    const double *log_mu_tmp,
    const double *x1,
    size_t m,
    double log_tr,
    double inv_2prior_var,
    int use_prior
) {
    double a = lo;
    double b = hi;
    double c = b - GOLDEN_PHI * (b - a);
    double d = a + GOLDEN_PHI * (b - a);
    double fc = cox_reid_apl(c, k_row, mu_tmp, log_mu_tmp, x1, m, log_tr, inv_2prior_var, use_prior);
    double fd = cox_reid_apl(d, k_row, mu_tmp, log_mu_tmp, x1, m, log_tr, inv_2prior_var, use_prior);

    for (int i = 0; i < GOLDEN_ITERS; ++i) {
        if (fc <= fd) {
            a = c;
            c = d;
            fc = fd;
            d = a + GOLDEN_PHI * (b - a);
            fd = cox_reid_apl(d, k_row, mu_tmp, log_mu_tmp, x1, m, log_tr, inv_2prior_var, use_prior);
        } else {
            b = d;
            d = c;
            fd = fc;
            c = b - GOLDEN_PHI * (b - a);
            fc = cox_reid_apl(c, k_row, mu_tmp, log_mu_tmp, x1, m, log_tr, inv_2prior_var, use_prior);
        }
    }
    return 0.5 * (a + b);
}

static void fit_gamma_trend_fixed(
    const double *base_mean,
    const double *alpha_arr,
    size_t g_count,
    double *a0_out,
    double *a1_out
) {
    double a0 = 0.1;
    double a1 = 1.0;

    for (int iter = 0; iter < TREND_ITERS; ++iter) {
        double s00 = 0.0, s01 = 0.0, s11 = 0.0;
        double r0 = 0.0, r1 = 0.0;
        for (size_t g = 0; g < g_count; ++g) {
            double y = alpha_arr[g];
            if (y <= 1e-6) {
                continue;
            }
            double bm = base_mean[g];
            if (bm <= 0.0) {
                continue;
            }
            double inv_m = 1.0 / bm;
            double tr = a0 + a1 * inv_m;
            double ratio = y / tr;
            if (ratio <= 1e-4 || ratio >= 15.0) {
                continue;
            }
            double w = 1.0 / (tr * tr);
            double w_invm = w * inv_m;
            s00 += w;
            s01 += w_invm;
            s11 += w_invm * inv_m;
            r0 += w * y;
            r1 += w_invm * y;
        }
        double det = s00 * s11 - s01 * s01;
        if (det > 1e-30) {
            double na0 = (s11 * r0 - s01 * r1) / det;
            double na1 = (s00 * r1 - s01 * r0) / det;
            a0 = (na0 > 1e-4) ? na0 : 1e-4;
            a1 = (na1 > 1e-4) ? na1 : 1e-4;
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

    if (p_u64 != 2 || g_u64 == 0 || m_u64 < 3 || g_u64 >= MAX_DIM || m_u64 >= MAX_DIM) {
        fprintf(stderr, "Error: unsupported dimensions G=%llu M=%llu P=%llu\n",
                (unsigned long long)g_u64,
                (unsigned long long)m_u64,
                (unsigned long long)p_u64);
        fclose(fp);
        return 4;
    }

    if (fseek(fp, 0, SEEK_END) != 0) {
        fprintf(stderr, "Error: cannot determine input file size\n");
        fclose(fp);
        return 3;
    }
    long file_size_l = ftell(fp);
    if (file_size_l < 32 || fseek(fp, 32, SEEK_SET) != 0) {
        fprintf(stderr, "Error: invalid input file size\n");
        fclose(fp);
        return 6;
    }
    uint64_t payload = (uint64_t)file_size_l - 32ULL;
    uint64_t per_sample = 16ULL + 4ULL * g_u64;
    if (payload / per_sample != m_u64 || payload % per_sample != 0ULL) {
        fprintf(stderr, "Error: file size %ld does not match header G=%llu M=%llu P=%llu\n",
                file_size_l,
                (unsigned long long)g_u64,
                (unsigned long long)m_u64,
                (unsigned long long)p_u64);
        fclose(fp);
        return 6;
    }

    size_t G = (size_t)g_u64;
    size_t M = (size_t)m_u64;
    size_t P = (size_t)p_u64;
    double inv_m = 1.0 / (double)M;
    double u_lo = log(MIN_DISP);
    double u_hi = log(fmax(10.0, (double)M));
    double ln_half = log(MIN_MU);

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

    size_t n0 = 0, n1 = 0;
    for (size_t j = 0; j < M; ++j) {
        double x0_j = x_mat[j * P + 0];
        double x1_j = x_mat[j * P + 1];
        if (x0_j != 1.0 || (x1_j != 0.0 && x1_j != 1.0)) {
            fprintf(stderr, "Error: design row %zu must be [1, 0] or [1, 1]\n", j);
            free(x_mat);
            free(counts);
            return 4;
        }
        if (x1_j == 0.0) {
            n0++;
        } else {
            n1++;
        }
    }
    if (n0 == 0 || n1 == 0) {
        fprintf(stderr, "Error: both design groups must have at least one sample\n");
        free(x_mat);
        free(counts);
        return 4;
    }

    double *sf = (double *)malloc(M * sizeof(double));
    double *log_sf = (double *)malloc(M * sizeof(double));
    double *x1 = (double *)malloc(M * sizeof(double));
    double *mu_tmp = (double *)malloc(M * sizeof(double));
    double *log_mu_tmp = (double *)malloc(M * sizeof(double));

    double *geo_log = (double *)malloc(G * sizeof(double));
    size_t *idx_buf = (size_t *)malloc(G * sizeof(size_t));
    double *sort_buf = (double *)malloc(G * sizeof(double));

    double *base_mean = (double *)malloc(G * sizeof(double));
    double *m0 = (double *)malloc(G * sizeof(double));
    double *m1 = (double *)malloc(G * sizeof(double));
    double *alpha_arr = (double *)malloc(G * sizeof(double));
    double *u_mle = (double *)malloc(G * sizeof(double));

    double *lfc = (double *)malloc(G * sizeof(double));
    double *lfc_se = (double *)malloc(G * sizeof(double));
    double *stat = (double *)malloc(G * sizeof(double));
    double *pval = (double *)malloc(G * sizeof(double));
    double *padj = (double *)malloc(G * sizeof(double));
    IndexedDouble *pval_order = (IndexedDouble *)malloc(G * sizeof(IndexedDouble));

    if (!sf || !log_sf || !x1 || !mu_tmp || !log_mu_tmp ||
        !geo_log || !idx_buf || !sort_buf ||
        !base_mean || !m0 || !m1 || !alpha_arr || !u_mle ||
        !lfc || !lfc_se || !stat || !pval || !padj || !pval_order) {
        fprintf(stderr, "Error: workspace allocation failed\n");
        free(pval_order);
        free(padj);
        free(pval);
        free(stat);
        free(lfc_se);
        free(lfc);
        free(u_mle);
        free(alpha_arr);
        free(m1);
        free(m0);
        free(base_mean);
        free(sort_buf);
        free(idx_buf);
        free(geo_log);
        free(log_mu_tmp);
        free(mu_tmp);
        free(x1);
        free(log_sf);
        free(sf);
        free(counts);
        free(x_mat);
        return 7;
    }

    for (size_t j = 0; j < M; ++j) {
        x1[j] = x_mat[j * P + 1];
    }
    double inv_n0 = 1.0 / (double)n0;
    double inv_n1 = 1.0 / (double)n1;

    /* Stage 1: Median-of-ratios size factors */
    size_t n_pos = 0;
    for (size_t g = 0; g < G; ++g) {
        const uint32_t *row = counts + g * M;
        int all_pos = 1;
        double sum_log = 0.0;
        for (size_t j = 0; j < M; ++j) {
            if (row[j] == 0U) {
                all_pos = 0;
                break;
            }
            sum_log += log((double)row[j]);
        }
        if (all_pos) {
            geo_log[n_pos] = sum_log * inv_m;
            idx_buf[n_pos] = g;
            n_pos++;
        }
    }

    for (size_t j = 0; j < M; ++j) {
        if (n_pos == 0) {
            sf[j] = 1.0;
            log_sf[j] = 0.0;
        } else {
            for (size_t i = 0; i < n_pos; ++i) {
                size_t g = idx_buf[i];
                sort_buf[i] = log((double)counts[g * M + j]) - geo_log[i];
            }
            double med = median_inplace(sort_buf, n_pos);
            log_sf[j] = med;
            sf[j] = exp(med);
        }
    }

    /* Stage 2: BaseMean, closed-form group means (m0, m1), single Cox-Reid APL golden-section MLE */
    for (size_t g = 0; g < G; ++g) {
        const uint32_t *row = counts + g * M;
        double sum_all = 0.0;
        double sum0 = 0.0;
        double sum1 = 0.0;
        for (size_t j = 0; j < M; ++j) {
            double q = (double)row[j] / sf[j];
            sum_all += q;
            if (x1[j] == 0.0) {
                sum0 += q;
            } else {
                sum1 += q;
            }
        }
        base_mean[g] = sum_all * inv_m;
        m0[g] = sum0 * inv_n0;
        m1[g] = sum1 * inv_n1;

        fill_mu_tmp(m0[g], m1[g], sf, x1, M, mu_tmp, log_mu_tmp);
        double u_best = maximize_log_disp_golden(
            u_lo, u_hi, row, mu_tmp, log_mu_tmp, x1, M, 0.0, 0.0, 0
        );
        u_mle[g] = u_best;
        alpha_arr[g] = exp(u_best);
    }

    /* Stage 3: Fixed 10-iteration Gamma-IRLS parametric trend (ratio cutoff 15.0) & prior variance */
    double trend_a0 = 0.1, trend_a1 = 1.0;
    fit_gamma_trend_fixed(base_mean, alpha_arr, G, &trend_a0, &trend_a1);

    size_t n_resid = 0;
    for (size_t g = 0; g < G; ++g) {
        if (alpha_arr[g] > 1e-6 && base_mean[g] > 0.0) {
            double log_tr = log(trend_a0 + trend_a1 / base_mean[g]);
            sort_buf[n_resid++] = u_mle[g] - log_tr;
        }
    }

    double s_lr = MIN_PRIOR_VAR;
    double prior_var = MIN_PRIOR_VAR;
    if (n_resid > 0) {
        double med_r = median_inplace(sort_buf, n_resid);
        for (size_t i = 0; i < n_resid; ++i) {
            sort_buf[i] = fabs(sort_buf[i] - med_r);
        }
        double mad_r = median_inplace(sort_buf, n_resid);
        s_lr = 1.4826 * mad_r;
        double df = (M > P) ? (double)(M - P) : 1.0;
        double exp_var = trigamma(0.5 * df);
        prior_var = fmax(s_lr * s_lr - exp_var, MIN_PRIOR_VAR);
    }
    double inv_2prior_var = 1.0 / (2.0 * prior_var);

    /* Stage 4: Empirical Bayes MAP dispersion shrinkage (single golden-section search, 2-SD outlier guard) */
    double outlier_shift = 2.0 * s_lr;
    for (size_t g = 0; g < G; ++g) {
        double bm_c = (base_mean[g] > 1e-6) ? base_mean[g] : 1e-6;
        double log_tr = log(trend_a0 + trend_a1 / bm_c);
        if (u_mle[g] > log_tr + outlier_shift) {
            continue;
        }
        const uint32_t *row = counts + g * M;
        fill_mu_tmp(m0[g], m1[g], sf, x1, M, mu_tmp, log_mu_tmp);
        double u_map = maximize_log_disp_golden(
            u_lo, u_hi, row, mu_tmp, log_mu_tmp, x1, M, log_tr, inv_2prior_var, 1
        );
        alpha_arr[g] = exp(u_map);
    }

    /* Stage 5: Final fixed 10-iteration 2x2 NB-GLM IRLS, Wald test, erfc p-value, single BH sort */
    for (size_t g = 0; g < G; ++g) {
        const uint32_t *row = counts + g * M;
        double alpha = alpha_arr[g];
        double b0 = log((m0[g] > 0.1) ? m0[g] : 0.1);
        double b1 = log((m1[g] > 0.1) ? m1[g] : 0.1) - b0;

        for (int iter = 0; iter < FINAL_GLM_ITERS; ++iter) {
            double i00 = 0.0, i01 = 0.0, i11 = 0.0;
            double rhs0 = 0.0, rhs1 = 0.0;
            for (size_t j = 0; j < M; ++j) {
                double x1_j = x1[j];
                double eta = b0 + b1 * x1_j;
                if (eta > 20.0) {
                    eta = 20.0;
                } else if (eta < -20.0) {
                    eta = -20.0;
                }
                double mu = sf[j] * exp(eta);
                double eta_c = eta;
                if (mu < MIN_MU) {
                    mu = MIN_MU;
                    eta_c = ln_half - log_sf[j];
                }
                double w = mu / (1.0 + alpha * mu);
                double z = eta_c + ((double)row[j] - mu) / mu;
                double wz = w * z;
                i00 += w;
                i01 += w * x1_j;
                i11 += w * x1_j * x1_j;
                rhs0 += wz;
                rhs1 += wz * x1_j;
            }
            i00 += 1e-6;
            i11 += 1e-6;
            double det = i00 * i11 - i01 * i01;
            b0 = (i11 * rhs0 - i01 * rhs1) / det;
            b1 = (i00 * rhs1 - i01 * rhs0) / det;
        }

        double i00 = 0.0, i01 = 0.0, i11 = 0.0;
        for (size_t j = 0; j < M; ++j) {
            double x1_j = x1[j];
            double eta = b0 + b1 * x1_j;
            if (eta > 20.0) {
                eta = 20.0;
            } else if (eta < -20.0) {
                eta = -20.0;
            }
            double mu = sf[j] * exp(eta);
            if (mu < MIN_MU) {
                mu = MIN_MU;
            }
            double w = mu / (1.0 + alpha * mu);
            i00 += w;
            i01 += w * x1_j;
            i11 += w * x1_j * x1_j;
        }
        i00 += 1e-6;
        i11 += 1e-6;
        double det = i00 * i11 - i01 * i01;
        double se_b1 = sqrt(i00 / det);

        double g_lfc = b1 * INV_LN2;
        double g_se = se_b1 * INV_LN2;
        double z = g_lfc / g_se;
        double p = erfc(fabs(z) * INV_SQRT2);
        if (p < 0.0) {
            p = 0.0;
        } else if (p > 1.0) {
            p = 1.0;
        }

        lfc[g] = g_lfc;
        lfc_se[g] = g_se;
        stat[g] = z;
        pval[g] = p;
        pval_order[g].idx = g;
        pval_order[g].val = p;
        pval_order[g].abs_stat = fabs(z);
    }

    qsort(pval_order, G, sizeof(IndexedDouble), cmp_indexed_pval_asc);

    double running_min = 1.0;
    size_t n_sig = 0, n_up = 0, n_down = 0;
    for (size_t rank = G; rank > 0; --rank) {
        size_t g = pval_order[rank - 1].idx;
        double adjusted = pval[g] * ((double)G / (double)rank);
        if (adjusted < running_min) {
            running_min = adjusted;
        }
        padj[g] = running_min;
        if (running_min < 0.05) {
            n_sig++;
            if (lfc[g] >= 1.0) {
                n_up++;
            } else if (lfc[g] <= -1.0) {
                n_down++;
            }
        }
    }

    if (argc == 3) {
        FILE *ofp = fopen(argv[2], "wb");
        if (!ofp) {
            fprintf(stderr, "Error: cannot open output file %s\n", argv[2]);
            return 8;
        }
        double *out_buf = (double *)malloc(G * 6 * sizeof(double));
        if (!out_buf) {
            fclose(ofp);
            return 9;
        }
        for (size_t g = 0; g < G; ++g) {
            out_buf[6 * g + 0] = base_mean[g];
            out_buf[6 * g + 1] = lfc[g];
            out_buf[6 * g + 2] = lfc_se[g];
            out_buf[6 * g + 3] = stat[g];
            out_buf[6 * g + 4] = pval[g];
            out_buf[6 * g + 5] = padj[g];
        }
        if (fwrite(out_buf, sizeof(double), G * 6, ofp) != G * 6) {
            fprintf(stderr, "Error: write failed\n");
            free(out_buf);
            fclose(ofp);
            return 10;
        }
        free(out_buf);
        fclose(ofp);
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

    /* Reuse pval_order[0..min(5, G)-1] directly — zero extra qsort. */
    size_t n_top = G < 5 ? G : 5;
    for (size_t i = 0; i < n_top; ++i) {
        size_t idx = pval_order[i].idx;
        printf("TOP%zu_IDX=%zu\n", i, idx);
        printf("TOP%zu_LFC=%.9f\n", i, lfc[idx]);
        printf("TOP%zu_STAT=%.9f\n", i, stat[idx]);
        printf("TOP%zu_PADJ=%.6e\n", i, padj[idx]);
    }

    free(pval_order);
    free(padj);
    free(pval);
    free(stat);
    free(lfc_se);
    free(lfc);
    free(u_mle);
    free(alpha_arr);
    free(m1);
    free(m0);
    free(base_mean);
    free(sort_buf);
    free(idx_buf);
    free(geo_log);
    free(log_mu_tmp);
    free(mu_tmp);
    free(x1);
    free(log_sf);
    free(sf);
    free(counts);
    free(x_mat);
    return 0;
}
