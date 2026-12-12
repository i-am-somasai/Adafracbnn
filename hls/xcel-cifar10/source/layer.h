#ifndef LAYER_H
#define LAYER_H

#include "typedefs.h"
#include "dimension_def.h"
#include "pgconv.h"
#include "weights_fracnet_64.h"
#include "conv_weights.h"
#include <iostream>
#if defined(OPT_SHADOW_CHECK) && !defined(__SYNTHESIS__)
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct OptShadowStats {
	long long qpack_calls;
	long long qpack_words_checked;
	long long qpack_unused_ch_diffs;
	long long avgpool_calls;
	long long avgpool_elems_checked;
};

inline OptShadowStats& opt_shadow_stats() {
	static OptShadowStats stats = {0, 0, 0, 0, 0};
	return stats;
}

inline void opt_shadow_print_summary() {
	const OptShadowStats& s = opt_shadow_stats();
	std::printf(
		"SHADOW_CHECK_SUMMARY qpack_calls=%lld qpack_words=%lld qpack_unused_ch_diffs=%lld avgpool_calls=%lld avgpool_elems=%lld\n",
		s.qpack_calls, s.qpack_words_checked, s.qpack_unused_ch_diffs,
		s.avgpool_calls, s.avgpool_elems_checked);
	std::fflush(stdout);
}

inline void opt_shadow_register_summary() {
	static bool registered = false;
	if (!registered) {
		registered = true;
		std::atexit(opt_shadow_print_summary);
	}
}
#endif

//---------------------
//   util functions
//---------------------

/* 2-bit Quantization function  */
inline uint2 to2bit(FIX_FM_acc x)
{
	const FIX_WT scale = 1.5;
	ap_ufixed<2, 2, AP_RND, AP_SAT> temp = (ap_ufixed<2, 2, AP_RND, AP_SAT>)((x+1)*scale);
	return (uint2)temp;
}

/* 
Quantize feature maps to 2 bits and do bit-packing
on MSB and LSB, respectively
*/
void quant_and_pack(
		FIX_FM_acc prior_outputs[CHANNEL_OUT/CHANNEL_OUT_T][CHANNEL_OUT_T][WIDTH][WIDTH],
		uint64 msb_buffer[CHANNEL_IN][WIDTH][WIDTH],
		int H_fmap,
		int in_channels
)
{
#ifdef OPT_QPACK
#if defined(OPT_SHADOW_CHECK) && !defined(__SYNTHESIS__)
	opt_shadow_register_summary();
	static uint64 shadow_msb_buffer[CHANNEL_IN][WIDTH][WIDTH];
	for (int p = 0; p < CHANNEL_IN; p++) {
		for (int r = 0; r < WIDTH; r++) {
			for (int c = 0; c < WIDTH; c++) {
				shadow_msb_buffer[p][r][c] = msb_buffer[p][r][c];
			}
		}
	}
#endif
#pragma HLS ARRAY_PARTITION variable=prior_outputs complete dim=1
#pragma HLS ARRAY_PARTITION variable=prior_outputs complete dim=2
#pragma HLS ARRAY_PARTITION variable=msb_buffer complete dim=1
	LOOP_Quant_Pack_row:
	for (int row = 0; row < H_fmap; row++) {
#pragma HLS LOOP_TRIPCOUNT min=8 max=32
		LOOP_Quant_Pack_col:
		for (int col = 0; col < H_fmap; col++) {
#pragma HLS LOOP_TRIPCOUNT min=8 max=32
#pragma HLS PIPELINE II=1
			uint64 msb_word = 0;
			uint64 lsb_word = 0;
			for (int ch_t = 0; ch_t < CHANNEL_OUT/CHANNEL_OUT_T; ch_t++) {
				int channel_start = ch_t * CHANNEL_OUT_T;
				for (int ch_offset = 0; ch_offset < CHANNEL_OUT_T; ch_offset++) {
					FIX_FM_acc raw_input = prior_outputs[ch_t][ch_offset][row][col];
					int ch = channel_start + ch_offset;
					uint2 val = (ch < in_channels) ? to2bit(raw_input) : (uint2)0;
					msb_word[63 - ch] = val[1];
					lsb_word[63 - ch] = val[0];
				}
			}
			msb_buffer[0][row][col] = msb_word;
			msb_buffer[1][row][col] = lsb_word;
		}
	}
#if defined(OPT_SHADOW_CHECK) && !defined(__SYNTHESIS__)
	{
		uint2 orig_val = 0;
		for (int ch_t = 0; ch_t < CHANNEL_OUT/CHANNEL_OUT_T; ch_t++) {
			for (int row = 0; row < H_fmap; row++) {
				for (int col = 0; col < H_fmap; col++) {
					int channel_start = ch_t * CHANNEL_OUT_T;
					for (int ch_offset = 0; ch_offset < CHANNEL_OUT_T; ch_offset++) {
						FIX_FM_acc raw_input = prior_outputs[ch_t][ch_offset][row][col];
						int ch = channel_start + ch_offset;
						if (ch < in_channels) {
							orig_val = to2bit(raw_input);
						} else {
							orig_val = 0;
						}
						shadow_msb_buffer[0][row][col][63 - ch] = orig_val[1];
						shadow_msb_buffer[1][row][col][63 - ch] = orig_val[0];
					}
				}
			}
		}
		// Bits 63..64-in_channels hold ch < in_channels; bits 63-in_channels..0 hold ch >= in_channels.
		uint64 unused_mask = (in_channels < 64) ? ((1ULL << (64 - in_channels)) - 1ULL) : 0ULL;
		OptShadowStats& stats = opt_shadow_stats();
		stats.qpack_calls++;
		for (int row = 0; row < H_fmap; row++) {
			for (int col = 0; col < H_fmap; col++) {
				uint64 diff0 = msb_buffer[0][row][col] ^ shadow_msb_buffer[0][row][col];
				uint64 diff1 = msb_buffer[1][row][col] ^ shadow_msb_buffer[1][row][col];
				if ((diff0 & unused_mask) != 0ULL) stats.qpack_unused_ch_diffs++;
				if ((diff1 & unused_mask) != 0ULL) stats.qpack_unused_ch_diffs++;
				assert(msb_buffer[0][row][col] == shadow_msb_buffer[0][row][col]);
				assert(msb_buffer[1][row][col] == shadow_msb_buffer[1][row][col]);
				stats.qpack_words_checked += 2;
			}
		}
	}
#endif
#else
	uint2 val = 0;
	LOOP_Quant_Pack:
	for (int ch_t=0; ch_t<CHANNEL_OUT/CHANNEL_OUT_T; ch_t++){
		for (int row=0; row<H_fmap; row++){
			for (int col=0; col<H_fmap; col++){
#pragma HLS PIPELINE
				int channel_start = ch_t*CHANNEL_OUT_T;
				for (int ch_offset=0; ch_offset<CHANNEL_OUT_T; ch_offset++){
					FIX_FM_acc raw_input = prior_outputs[ch_t][ch_offset][row][col];
					int ch = channel_start + ch_offset;
					if (ch < in_channels) {
						val = to2bit(raw_input);
					} else {
						val = 0;
					}
					msb_buffer[0][row][col][63 - ch] = val[1];
					msb_buffer[1][row][col][63 - ch] = val[0];
				}
			}
		}
	}
#endif
}

/* Batchnorm layer for the input conv layer (No activation functions) */
inline void bn1(
		FIX_FM_acc out_buf[CHANNEL_OUT/CHANNEL_OUT_T][CHANNEL_OUT_T][WIDTH][WIDTH],
		int16 block_t0[CHANNEL_OUT_T][WIDTH][WIDTH],

		const FIX_WT *bn_weight,
		const FIX_WT *bn_bias,

		int stride,
		int channel_tile,
		int H_fmap
)
{

	for (int row = 0; row < H_fmap; row ++) {
		for (int col = 0; col < H_fmap; col ++) {
#pragma HLS PIPELINE
			for (int ch = 0; ch < OUT_CHANNEL_PARALLELISM; ch ++) {
				out_buf[channel_tile][ch][row][col] = bn_weight[ch]*block_t0[ch][row+1][col+1] + bn_bias[ch];
			}
		}
	}
}

/* Batchnorm+activation+shortcut functions for conv layers other than the input layer */
void bn_relu_shortcut(
		FIX_FM_acc residual[CHANNEL_OUT/CHANNEL_OUT_T][CHANNEL_OUT_T][WIDTH][WIDTH],
		int16 block_t0[CHANNEL_OUT_T][WIDTH][WIDTH],
		int16 block_t1[CHANNEL_OUT_T][WIDTH][WIDTH],

		const FIX_WT *bn_weight_0,
		const FIX_WT *bn_weight_1,
		const FIX_WT *bn_bias_0,
		const FIX_WT *bn_bias_1,
		const FIX_WT *relu_x_bias,
		const FIX_WT *relu_y_bias,
		const FIX_WT *relu_weight,

		int stride,
		int channel_tile,
		int H_fmap,
		int out_channels,
		bool lsb_active = true
)
{
	FIX_FM_acc out_feature_t0[BN_CHANNEL_PARALLELISM];
	FIX_FM_acc out_feature_t1[BN_CHANNEL_PARALLELISM];
#pragma HLS ARRAY_PARTITION variable=out_feature_t0 complete dim=1
#pragma HLS ARRAY_PARTITION variable=out_feature_t1 complete dim=1

	const FIX_WT msb_scale = 2.0/3.0;
	const FIX_WT lsb_scale = 1.0/3.0;

	LOOP_BN_RELU_SC:
	for (int i=0; i<H_fmap; i++) {
		for (int j=0; j<H_fmap; j++) {
#pragma HLS PIPELINE

			// Merge Tile
			for (int ch_offset=0; ch_offset<BN_CHANNEL_PARALLELISM; ch_offset++){
				out_feature_t0[ch_offset] = block_t0[ch_offset][i*stride+1][j*stride+1];
				out_feature_t1[ch_offset] = lsb_active ? block_t1[ch_offset][i*stride+1][j*stride+1] : (int16)0;
			}
			for (int ch_offset=0; ch_offset<BN_CHANNEL_PARALLELISM; ch_offset++){
				out_feature_t0[ch_offset] *= msb_scale;
				out_feature_t0[ch_offset] += (out_feature_t1[ch_offset]*lsb_scale);
			}

			// Load Residual
			for (int channel_pt=0; channel_pt<BN_CHANNEL_PARALLELISM; channel_pt++) {
				out_feature_t1[channel_pt] = residual[channel_tile][channel_pt][i][j];
			}

			// Batch Normalization
			for (int channel_pt=0; channel_pt<BN_CHANNEL_PARALLELISM; channel_pt++) {
				out_feature_t0[channel_pt] = bn_weight_0[channel_pt]*out_feature_t0[channel_pt] + bn_bias_0[channel_pt]; // the first row and column are invalid
			}

			// ReLU
			for (int channel_pt=0; channel_pt<BN_CHANNEL_PARALLELISM; channel_pt++) {
				out_feature_t0[channel_pt] += relu_x_bias[channel_pt];
				if (out_feature_t0[channel_pt] < 0) out_feature_t0[channel_pt] *= relu_weight[channel_pt];
				out_feature_t0[channel_pt] += relu_y_bias[channel_pt];
			}

			// Shortcut
			for (int channel_pt=0; channel_pt<BN_CHANNEL_PARALLELISM; channel_pt++) {
				out_feature_t1[channel_pt] += out_feature_t0[channel_pt];
			}

			// Batch Normalization and Write-back
			for (int channel_pt=0; channel_pt<BN_CHANNEL_PARALLELISM; channel_pt++) {
				residual[channel_tile][channel_pt][i][j] = bn_weight_1[channel_pt]*out_feature_t1[channel_pt] + bn_bias_1[channel_pt];
			}
		}
	}
}

/* 
Used for the shorcut in downsample layers 
To make sure its dimensionality matches with the residual outputs
*/
void avgpool_concat(
		FIX_FM_acc outputs[CHANNEL_OUT/CHANNEL_OUT_T][CHANNEL_OUT_T][WIDTH][WIDTH],
		int H_fmap,
		int in_channels
)
{
#pragma HLS ARRAY_PARTITION variable=outputs complete dim=1
#pragma HLS ARRAY_PARTITION variable=outputs complete dim=2

	int in_channel_blocks = in_channels/BN_CHANNEL_PARALLELISM;

	FIX_FM_acc out_feature[BN_CHANNEL_PARALLELISM];
#pragma HLS ARRAY_PARTITION variable=out_feature complete dim=1
	FIX_FM_acc out_tmp[BN_CHANNEL_PARALLELISM][WIDTH/2][WIDTH/2];
#pragma HLS ARRAY_PARTITION variable=out_tmp complete dim=1

#ifdef OPT_AVGPOOL
#if defined(OPT_SHADOW_CHECK) && !defined(__SYNTHESIS__)
	opt_shadow_register_summary();
	static FIX_FM_acc shadow_avg_outputs[CHANNEL_OUT/CHANNEL_OUT_T][CHANNEL_OUT_T][WIDTH][WIDTH];
	for (int t = 0; t < CHANNEL_OUT/CHANNEL_OUT_T; t++) {
		for (int c = 0; c < CHANNEL_OUT_T; c++) {
			for (int r = 0; r < WIDTH; r++) {
				for (int col = 0; col < WIDTH; col++) {
					shadow_avg_outputs[t][c][r][col] = outputs[t][c][r][col];
				}
			}
		}
	}
#endif
	LOOP_avgpool:
	for (int tile=0; tile < in_channel_blocks; tile ++) {
		for (int i = 0; i < H_fmap; i ++){
			for (int j = 0; j < H_fmap; j ++){
				for (int ii = 0; ii < 2; ii ++){
#pragma HLS PIPELINE II=1
					for (int channel_pt = 0; channel_pt < BN_CHANNEL_PARALLELISM; channel_pt ++){
						FIX_FM_acc p0 = outputs[tile][channel_pt][i*2 + ii][j*2];
						FIX_FM_acc p1 = outputs[tile][channel_pt][i*2 + ii][j*2 + 1];
						FIX_FM_acc sum = (ii == 0) ? (FIX_FM_acc)(p0 + p1) : (FIX_FM_acc)((out_feature[channel_pt] + p0) + p1);
						out_feature[channel_pt] = sum;
						if (ii == 1) {
							out_tmp[channel_pt][i][j] = sum / (FIX_FM_acc)4.0;
						}
					}
				}
			}
		}
		for (int i = 0; i < H_fmap; i ++){
			for (int j = 0; j < H_fmap; j ++){
#pragma HLS PIPELINE
				for (int channel_pt = 0; channel_pt < BN_CHANNEL_PARALLELISM; channel_pt ++){
					outputs[tile][channel_pt][i][j] = out_tmp[channel_pt][i][j];
					outputs[tile+in_channel_blocks][channel_pt][i][j] = out_tmp[channel_pt][i][j];
				}
			}
		}
	}
#if defined(OPT_SHADOW_CHECK) && !defined(__SYNTHESIS__)
	{
		static FIX_FM_acc shadow_out_feature[BN_CHANNEL_PARALLELISM];
		static FIX_FM_acc shadow_out_tmp[BN_CHANNEL_PARALLELISM][WIDTH/2][WIDTH/2];
		for (int i = 0; i < WIDTH/2; i++) {
			for (int j = 0; j < WIDTH/2; j++) {
				for (int channel_pt = 0; channel_pt < BN_CHANNEL_PARALLELISM; channel_pt++) {
					shadow_out_tmp[channel_pt][i][j] = 0;
				}
			}
		}
		for (int tile = 0; tile < in_channel_blocks; tile++) {
			for (int i = 0; i < H_fmap; i++) {
				for (int j = 0; j < H_fmap; j++) {
					for (int ii = 0; ii < 2; ii++) {
						for (int jj = 0; jj < 2; jj++) {
							for (int channel_pt = 0; channel_pt < BN_CHANNEL_PARALLELISM; channel_pt++) {
								if (ii + jj == 0) {
									shadow_out_feature[channel_pt] = shadow_avg_outputs[tile][channel_pt][i*2 + ii][j*2 + jj];
								} else {
									shadow_out_feature[channel_pt] += shadow_avg_outputs[tile][channel_pt][i*2 + ii][j*2 + jj];
								}
							}
							for (int channel_pt = 0; channel_pt < BN_CHANNEL_PARALLELISM; channel_pt++) {
								shadow_out_tmp[channel_pt][i][j] = shadow_out_feature[channel_pt] / (FIX_FM_acc)4.0;
							}
						}
					}
				}
			}
			for (int i = 0; i < H_fmap; i++) {
				for (int j = 0; j < H_fmap; j++) {
					for (int channel_pt = 0; channel_pt < BN_CHANNEL_PARALLELISM; channel_pt++) {
						shadow_avg_outputs[tile][channel_pt][i][j] = shadow_out_tmp[channel_pt][i][j];
						shadow_avg_outputs[tile+in_channel_blocks][channel_pt][i][j] = shadow_out_tmp[channel_pt][i][j];
					}
				}
			}
		}
		OptShadowStats& stats = opt_shadow_stats();
		stats.avgpool_calls++;
		for (int t = 0; t < 2 * in_channel_blocks; t++) {
			for (int c = 0; c < BN_CHANNEL_PARALLELISM; c++) {
				for (int i = 0; i < H_fmap; i++) {
					for (int j = 0; j < H_fmap; j++) {
#ifdef SW_TEST
						assert(std::memcmp(&outputs[t][c][i][j], &shadow_avg_outputs[t][c][i][j], sizeof(FIX_FM_acc)) == 0);
#else
						assert(outputs[t][c][i][j].range(15, 0) == shadow_avg_outputs[t][c][i][j].range(15, 0));
#endif
						stats.avgpool_elems_checked++;
					}
				}
			}
		}
	}
#endif
#else
	LOOP_init:
	for (int i = 0; i < WIDTH/2; i ++){
		for (int j = 0; j < WIDTH/2; j ++){
#pragma HLS PIPELINE
			for (int channel_pt = 0; channel_pt < BN_CHANNEL_PARALLELISM; channel_pt ++){
				out_tmp[channel_pt][i][j] = 0;
			}
		}
	}
	LOOP_avgpool:
	for (int tile=0; tile < in_channel_blocks; tile ++) {
		for (int i = 0; i < H_fmap; i ++){
			for (int j = 0; j < H_fmap; j ++){
				for (int ii = 0; ii < 2; ii ++){
					for (int jj = 0; jj < 2; jj ++){
#pragma HLS PIPELINE
						for (int channel_pt = 0; channel_pt < BN_CHANNEL_PARALLELISM; channel_pt ++){
							if (ii + jj == 0) {
								out_feature[channel_pt] = outputs[tile][channel_pt][i*2 + ii][j*2 + jj];;
							} else{
								out_feature[channel_pt] += outputs[tile][channel_pt][i*2 + ii][j*2 + jj];;
							}
						}
						for (int channel_pt = 0; channel_pt < BN_CHANNEL_PARALLELISM; channel_pt ++){
							out_tmp[channel_pt][i][j] = out_feature[channel_pt]/(FIX_FM_acc)4.0;
						}
					}
				}
			}
		}
		for (int i = 0; i < H_fmap; i ++){
			for (int j = 0; j < H_fmap; j ++){
#pragma HLS PIPELINE
				for (int channel_pt = 0; channel_pt < BN_CHANNEL_PARALLELISM; channel_pt ++){
					outputs[tile][channel_pt][i][j] = out_tmp[channel_pt][i][j];
					outputs[tile+in_channel_blocks][channel_pt][i][j] = out_tmp[channel_pt][i][j];
				}
			}
		}
	}
#endif

}

/* The final pooling layer before the FC layer */
void avgpool_8x8(
		FIX_FM_acc inputs[CHANNEL_OUT/CHANNEL_OUT_T][CHANNEL_OUT_T][WIDTH][WIDTH],
		FIX_32_10 outputs[CHANNEL_OUT]
)
{
#pragma HLS ARRAY_PARTITION variable=inputs complete dim=2

	FIX_32_10 tmp[CHANNEL_OUT_T];
#pragma HLS ARRAY_PARTITION variable=tmp complete dim=1

	LOOP_avgpool_8x8:
	for (int tile = 0; tile < CHANNEL_OUT/OUT_CHANNEL_PARALLELISM; tile ++) {
		for (int k = 0; k < OUT_CHANNEL_PARALLELISM; k ++) {
#pragma HLS PIPELINE
			tmp[k] = 0;
		}
		for (int i = 0; i < 8; i ++) {
			for (int j = 0; j < 8; j ++) {
#pragma HLS PIPELINE
				for (int ch = 0; ch < OUT_CHANNEL_PARALLELISM; ch ++) {
					tmp[ch] += inputs[tile][ch][i][j];
				}
			}
		}
		for (int k = 0; k < OUT_CHANNEL_PARALLELISM; k++) {
#pragma HLS PIPELINE
			outputs[tile*OUT_CHANNEL_PARALLELISM + k] = tmp[k]/(FIX_32_10)64.0;
		}
	}
}

/* FC layer */
void matmul(
		FIX_32_10 inputs[64],
		const FIX_WT linear_weight[10][64],
		const FIX_WT linear_bias[10],
		FIX_32_10 outputs[10]
)
{
#pragma HLS ARRAY_PARTITION variable=linear_weight complete dim=1
#pragma HLS ARRAY_PARTITION variable=linear_bias complete dim=1

	FIX_FM_acc buf[10];
#pragma HLS ARRAY_PARTITION variable=buf complete dim=1

	for(int coo = 0; coo < 10; coo ++) {
#pragma HLS PIPELINE
		buf[coo] = linear_bias[coo];
	}

	for(int cii = 0; cii < 64; cii++) {
#pragma HLS PIPELINE
		FIX_FM_acc tmp_in = inputs[cii];
		FIX_FM_acc tmp_wt[10];
#pragma HLS ARRAY_PARTITION variable=tmp_wt complete dim=1
		for(int coo = 0; coo < 10; coo ++) {
			tmp_wt[coo] = linear_weight[coo][cii];
		}
		for(int coo = 0; coo < 10; coo ++) {
			buf[coo] += tmp_in*tmp_wt[coo];
		}
	}

	for(int coo = 0; coo < 10; coo ++) {
#pragma HLS PIPELINE
		outputs[coo] = buf[coo];
	}
}

#endif
