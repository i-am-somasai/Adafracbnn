#include "bnn.h"
#include "layer.h"

using namespace std;

#ifndef __SYNTHESIS__
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
bool hls_debug_log = false;
int sim_msb_tile_calls = 0;
int sim_lsb_tile_calls = 0;
int sim_lsb_conv1_calls = 0;
int sim_lsb_conv1_skipped_calls = 0;
int sim_lsb_gated_calls = 0;
int sim_lsb_skipped_calls = 0;
static int sim_call_count = 0;
#ifndef BASELINE_NO_GATE
static int sim_prev_enabled = 0;
static const int kExpectedLayerOn[18] = {
    10, 10, 6, 8, 6, 8,
    4, 10, 5, 7, 7, 7,
    0, 7, 6, 4, 1, 0
};
#endif
static inline void hls_dump_2bit_act(
    int layer_idx,
    const uint64 msb_fmap[3][WIDTH][WIDTH],
    int H_fmap_in,
    int in_channels
) {
    const char *dump_dir = std::getenv("HLS_ACT_DUMP_DIR");
    int img_idx = sim_call_count - 1;
    if (!dump_dir || img_idx < 0 || img_idx >= 4) return;
    char path[512];
    std::snprintf(path, sizeof(path), "%s/act_img%d_l%02d.bin", dump_dir, img_idx, layer_idx);
    std::ofstream ofs(path, std::ios::out | std::ios::binary);
    if (!ofs) return;
    for (int c = 0; c < in_channels; c++) {
        for (int r = 0; r < H_fmap_in; r++) {
            for (int col = 0; col < H_fmap_in; col++) {
                unsigned char q = static_cast<unsigned char>(
                    (msb_fmap[0][r][col][63 - c] << 1) |
                     msb_fmap[1][r][col][63 - c]
                );
                ofs.write(reinterpret_cast<const char *>(&q), 1);
            }
        }
    }
}
static inline void hls_check_layer_entry(
    int layer_idx,
    int expected_offset,
    const uint64 msb_fmap[3][WIDTH][WIDTH],
    int H_fmap_in,
    int in_channels
) {
#ifndef BASELINE_NO_GATE
    assert(gate_idx == expected_offset);
    if (layer_idx > 0) {
        assert((enabled_gates_count - sim_prev_enabled) == kExpectedLayerOn[layer_idx - 1]);
    }
    sim_prev_enabled = enabled_gates_count;
#else
    (void)expected_offset;
#endif
    hls_dump_2bit_act(layer_idx, msb_fmap, H_fmap_in, in_channels);
}
#endif


#ifndef BASELINE_NO_GATE
// --------------------------------------------------
// Global gate pointer for Adaptive PG
// --------------------------------------------------
int gate_idx = 0;
int enabled_gates_count = 0;
#endif

//--------------------
//  Top Function 
//--------------------
void FracNet_T(
        uint64 image[3][32][32],
        float output[10]
)
{
#ifndef BASELINE_NO_GATE
    // 🔴 REQUIRED: reset gate index ONCE per inference
    gate_idx = 0;
    enabled_gates_count = 0;
#endif

#ifndef __SYNTHESIS__
    hls_debug_log = (sim_call_count == 0);
    sim_call_count++;
    sim_msb_tile_calls = 0;
    sim_lsb_tile_calls = 0;
    sim_lsb_conv1_calls = 0;
    sim_lsb_conv1_skipped_calls = 0;
    sim_lsb_gated_calls = 0;
    sim_lsb_skipped_calls = 0;
#ifndef BASELINE_NO_GATE
    sim_prev_enabled = 0;
#endif
    if (hls_debug_log) {
        cout << "Hardware: Starting FracNet_T" << endl;
    }
#endif


#pragma HLS INTERFACE m_axi depth=3072 port=image offset=slave bundle=IMG
#pragma HLS INTERFACE m_axi depth=10 port=output offset=slave bundle=RESULT
#pragma HLS INTERFACE s_axilite port=return bundle=CTRL

#pragma HLS ALLOCATION instances=binary_conv3x3_tile limit=1 function
#pragma HLS ALLOCATION instances=bn_relu_shortcut limit=1 function
#pragma HLS ALLOCATION instances=quant_and_pack limit=1 function
#ifdef MEM_OPT
#pragma HLS RESOURCE variable=conv_weight_all core=ROM_1P_LUTRAM
#endif

    uint64 msb_fmap[3][WIDTH][WIDTH];
#pragma HLS ARRAY_PARTITION variable=msb_fmap complete dim=1
#ifdef OPT_MSB_REG
#pragma HLS RESOURCE variable=msb_fmap core=RAM_2P_BRAM latency=2
#endif
#pragma HLS ARRAY_PARTITION variable=lsb_fmap complete dim=1

    FIX_FM_acc out_buf_0[CHANNEL_OUT/CHANNEL_OUT_T][CHANNEL_OUT_T][WIDTH][WIDTH];
    int16 out_buf_t0[CHANNEL_OUT_T][WIDTH][WIDTH];
    int16 out_buf_t1[CHANNEL_OUT_T][WIDTH][WIDTH];
#pragma HLS ARRAY_PARTITION variable=out_buf_0 complete dim=1
#pragma HLS ARRAY_PARTITION variable=out_buf_0 complete dim=2
#pragma HLS ARRAY_PARTITION variable=out_buf_t0 complete dim=1
#pragma HLS ARRAY_PARTITION variable=out_buf_t1 complete dim=1

    /* Initialize the buffers to 0 */
    global_buffer_init_0:
    for (int i = 0; i < WIDTH; i++) {
        for (int j = 0; j < WIDTH; j++) {
#pragma HLS PIPELINE
            for (int k = 0; k < 3; k++) {
                msb_fmap[k][i][j] = 0;
            }
            for (int c = 0; c < CHANNEL_OUT/CHANNEL_OUT_T; c++) {
                for (int k = 0; k < CHANNEL_OUT_T; k++) {
                    out_buf_0[c][k][i][j] = 0;
                }
            }
            for (int k = 0; k < CHANNEL_OUT_T; k++) {
                out_buf_t0[k][i][j] = 0;
                out_buf_t1[k][i][j] = 0;
            }
        }
    }

	int H_fmap_in, H_fmap_out, in_channels, in_channels_after_pack; 
    int out_channels, out_channel_start, stride, conv_weight_ptr;



	////////////////////////////////////////////////
	//////////// GET IMAGE /////////////////////////
	////////////////////////////////////////////////

#ifdef OPT_GETIMG
	const uint64* img_flat = &image[0][0][0];
	LOOP_GetImg:
	for (int idx = 0; idx < 3072; idx++) {
#pragma HLS PIPELINE II=1
		int c = idx >> 10;
		int row = (idx >> 5) & 31;
		int col = idx & 31;
		msb_fmap[c][row][col] = img_flat[idx];
	}
#else
	LOOP_GetImg:
	for (int c = 0; c < 3; c ++) {
		for (int row = 0; row < 32; row ++) {
			for (int col = 0; col < 32; col ++) {
				//#pragma HLS PIPELINE
				msb_fmap[c][row][col] = image[c][row][col];
			}
		}
	}
#endif

	////////////////////////////////////////////////
	//////////// CONV 1 Binary /////////////////////
	////////////////////////////////////////////////

	in_channels = 32;
	in_channels_after_pack = 3;
	out_channels = 16;
	H_fmap_out = 32;
	conv_weight_ptr = 0;

    LOOP_Conv1:
#ifndef __SYNTHESIS__
    if (hls_debug_log) {
        cout << "Hardware: Executing LOOP_Conv1" << endl;
    }
#endif

    for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++){
        int c_in = 0;
        pg_conv3x3_tile(
                msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
                out_buf_t0, out_buf_t1,
                layer1_0_conv1_threshold_fix[c_out],
                c_in, in_channels, H_fmap_out, false
        );
        conv_weight_ptr += 1;
        c_in = 1;
        pg_conv3x3_tile(
                msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
                out_buf_t0, out_buf_t1,
                layer1_0_conv1_threshold_fix[c_out],
                c_in, in_channels, H_fmap_out, false
        );
        conv_weight_ptr += 1;
        c_in = 2;
        pg_conv3x3_tile(
                msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
                out_buf_t0, out_buf_t1,
                layer1_0_conv1_threshold_fix[c_out],
                c_in, in_channels, H_fmap_out, false
        );
        conv_weight_ptr += 1;

        bn1(
                out_buf_0, out_buf_t0,
                bn1_weight_fix[c_out], bn1_bias_fix[c_out],
                stride, c_out, H_fmap_out
        );
    }


	////////////////////////////////////////////////
	//////////// LAYER 1 ///////////////////////////
	////////////////////////////////////////////////

	H_fmap_in = 32;
	H_fmap_out = 32;
	in_channels = 16;
	in_channels_after_pack = 1;
	out_channels = 16;
	stride = 1;

	////////////////////////////////////////////////
	//////////// layer1_0 PG1 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(0, 0, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer1_0_PGConv1:
#ifndef __SYNTHESIS__
    if (hls_debug_log) {
        cout << "Hardware: Executing Layer 1" << endl;
    }
#endif

	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
                layer1_0_conv1_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer1_0_bn1_weight_fix[c_out],
				layer1_0_bn3_weight_fix[c_out],
				layer1_0_bn1_bias_fix[c_out],
				layer1_0_bn3_bias_fix[c_out],
				layer1_0_rprelu1_shift_x_bias_fix[c_out],
				layer1_0_rprelu1_shift_y_bias_fix[c_out],
				layer1_0_rprelu1_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer1_0 PG2 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(1, 16, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer1_0_PGConv2:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer1_0_conv2_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer1_0_bn2_weight_fix[c_out],
				layer1_0_bn4_weight_fix[c_out],
				layer1_0_bn2_bias_fix[c_out],
				layer1_0_bn4_bias_fix[c_out],
				layer1_0_rprelu2_shift_x_bias_fix[c_out],
				layer1_0_rprelu2_shift_y_bias_fix[c_out],
				layer1_0_rprelu2_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer1_1 PG1 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(2, 32, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer1_1_PGConv1:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer1_1_conv1_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer1_1_bn1_weight_fix[c_out],
				layer1_1_bn3_weight_fix[c_out],
				layer1_1_bn1_bias_fix[c_out],
				layer1_1_bn3_bias_fix[c_out],
				layer1_1_rprelu1_shift_x_bias_fix[c_out],
				layer1_1_rprelu1_shift_y_bias_fix[c_out],
				layer1_1_rprelu1_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer1_1 PG2 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(3, 48, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer1_1_PGConv2:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer1_1_conv2_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer1_1_bn2_weight_fix[c_out],
				layer1_1_bn4_weight_fix[c_out],
				layer1_1_bn2_bias_fix[c_out],
				layer1_1_bn4_bias_fix[c_out],
				layer1_1_rprelu2_shift_x_bias_fix[c_out],
				layer1_1_rprelu2_shift_y_bias_fix[c_out],
				layer1_1_rprelu2_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer1_2 PG1 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(4, 64, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer1_2_PGConv1:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer1_2_conv1_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer1_2_bn1_weight_fix[c_out],
				layer1_2_bn3_weight_fix[c_out],
				layer1_2_bn1_bias_fix[c_out],
				layer1_2_bn3_bias_fix[c_out],
				layer1_2_rprelu1_shift_x_bias_fix[c_out],
				layer1_2_rprelu1_shift_y_bias_fix[c_out],
				layer1_2_rprelu1_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer1_2 PG2 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(5, 80, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer1_2_PGConv2:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer1_2_conv2_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer1_2_bn2_weight_fix[c_out],
				layer1_2_bn4_weight_fix[c_out],
				layer1_2_bn2_bias_fix[c_out],
				layer1_2_bn4_bias_fix[c_out],
				layer1_2_rprelu2_shift_x_bias_fix[c_out],
				layer1_2_rprelu2_shift_y_bias_fix[c_out],
				layer1_2_rprelu2_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// LAYER 2 Downsample ////////////////
	////////////////////////////////////////////////

	H_fmap_in = 32;
	H_fmap_out = 16;
	in_channels = 16;
	in_channels_after_pack = 1;
	out_channels = 32;
	stride = 2;

	////////////////////////////////////////////////
	//////////// layer2_0 PG1 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
	avgpool_concat(out_buf_0, H_fmap_out, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(6, 96, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer2_0_PGConv1:
#ifndef __SYNTHESIS__
    if (hls_debug_log) {
        cout << "Hardware: Executing Layer 2" << endl;
    }
#endif

	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer2_0_conv1_threshold_fix[c_out],
				c_in, in_channels, H_fmap_in, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer2_0_bn1_weight_fix[c_out],
				layer2_0_bn3_weight_fix[c_out],
				layer2_0_bn1_bias_fix[c_out],
				layer2_0_bn3_bias_fix[c_out],
				layer2_0_rprelu1_shift_x_bias_fix[c_out],
				layer2_0_rprelu1_shift_y_bias_fix[c_out],
				layer2_0_rprelu1_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// LAYER 2 ///////////////////////////
	////////////////////////////////////////////////

	H_fmap_in = 16;
	H_fmap_out = 16;
	in_channels = 32;
	in_channels_after_pack = 1;
	out_channels = 32;
	stride = 1;

	////////////////////////////////////////////////
	//////////// layer2_0 PG2 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(7, 128, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer2_0_PGConv2:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer2_0_conv2_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer2_0_bn2_weight_fix[c_out],
				layer2_0_bn4_weight_fix[c_out],
				layer2_0_bn2_bias_fix[c_out],
				layer2_0_bn4_bias_fix[c_out],
				layer2_0_rprelu2_shift_x_bias_fix[c_out],
				layer2_0_rprelu2_shift_y_bias_fix[c_out],
				layer2_0_rprelu2_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer2_1 PG1 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(8, 160, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer2_1_PGConv1:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer2_1_conv1_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer2_1_bn1_weight_fix[c_out],
				layer2_1_bn3_weight_fix[c_out],
				layer2_1_bn1_bias_fix[c_out],
				layer2_1_bn3_bias_fix[c_out],
				layer2_1_rprelu1_shift_x_bias_fix[c_out],
				layer2_1_rprelu1_shift_y_bias_fix[c_out],
				layer2_1_rprelu1_prelu_weight_fix[c_out],


				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer2_1 PG2 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(9, 192, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer2_1_PGConv2:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer2_1_conv2_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer2_1_bn2_weight_fix[c_out],
				layer2_1_bn4_weight_fix[c_out],
				layer2_1_bn2_bias_fix[c_out],
				layer2_1_bn4_bias_fix[c_out],
				layer2_1_rprelu2_shift_x_bias_fix[c_out],
				layer2_1_rprelu2_shift_y_bias_fix[c_out],
				layer2_1_rprelu2_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer2_2 PG1 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(10, 224, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer2_2_PGConv1:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer2_2_conv1_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer2_2_bn1_weight_fix[c_out],
				layer2_2_bn3_weight_fix[c_out],
				layer2_2_bn1_bias_fix[c_out],
				layer2_2_bn3_bias_fix[c_out],
				layer2_2_rprelu1_shift_x_bias_fix[c_out],
				layer2_2_rprelu1_shift_y_bias_fix[c_out],
				layer2_2_rprelu1_prelu_weight_fix[c_out],


				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer2_2 PG2 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(11, 256, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer2_2_PGConv2:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer2_2_conv2_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer2_2_bn2_weight_fix[c_out],
				layer2_2_bn4_weight_fix[c_out],
				layer2_2_bn2_bias_fix[c_out],
				layer2_2_bn4_bias_fix[c_out],
				layer2_2_rprelu2_shift_x_bias_fix[c_out],
				layer2_2_rprelu2_shift_y_bias_fix[c_out],
				layer2_2_rprelu2_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// LAYER 3 Downsample ////////////////
	////////////////////////////////////////////////

	H_fmap_in = 16;
	H_fmap_out = 8;
	in_channels = 32;
	in_channels_after_pack = 1;
	out_channels = 64;
	stride = 2;

	////////////////////////////////////////////////
	//////////// layer3_0 PG1 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
	avgpool_concat(out_buf_0, H_fmap_out, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(12, 288, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer3_0_PGConv1:
#ifndef __SYNTHESIS__
    if (hls_debug_log) {
        cout << "Hardware: Executing Layer 3" << endl;
    }
#endif

	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer3_0_conv1_threshold_fix[c_out],
				c_in, in_channels, H_fmap_in, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer3_0_bn1_weight_fix[c_out],
				layer3_0_bn3_weight_fix[c_out],
				layer3_0_bn1_bias_fix[c_out],
				layer3_0_bn3_bias_fix[c_out],
				layer3_0_rprelu1_shift_x_bias_fix[c_out],
				layer3_0_rprelu1_shift_y_bias_fix[c_out],
				layer3_0_rprelu1_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// LAYER 3 ///////////////////////////
	////////////////////////////////////////////////

	H_fmap_in = 8;
	H_fmap_out = 8;
	in_channels = 64;
	in_channels_after_pack = 1;
	out_channels = 64;
	stride = 1;

	////////////////////////////////////////////////
	//////////// layer3_0 PG2 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(13, 352, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer3_0_PGConv2:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer3_0_conv2_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer3_0_bn2_weight_fix[c_out],
				layer3_0_bn4_weight_fix[c_out],
				layer3_0_bn2_bias_fix[c_out],
				layer3_0_bn4_bias_fix[c_out],
				layer3_0_rprelu2_shift_x_bias_fix[c_out],
				layer3_0_rprelu2_shift_y_bias_fix[c_out],
				layer3_0_rprelu2_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer3_1 PG1 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(14, 416, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer3_1_PGConv1:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer3_1_conv1_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer3_1_bn1_weight_fix[c_out],
				layer3_1_bn3_weight_fix[c_out],
				layer3_1_bn1_bias_fix[c_out],
				layer3_1_bn3_bias_fix[c_out],
				layer3_1_rprelu1_shift_x_bias_fix[c_out],
				layer3_1_rprelu1_shift_y_bias_fix[c_out],
				layer3_1_rprelu1_prelu_weight_fix[c_out],


				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer3_1 PG2 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(15, 480, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer3_1_PGConv2:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer3_1_conv2_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer3_1_bn2_weight_fix[c_out],
				layer3_1_bn4_weight_fix[c_out],
				layer3_1_bn2_bias_fix[c_out],
				layer3_1_bn4_bias_fix[c_out],
				layer3_1_rprelu2_shift_x_bias_fix[c_out],
				layer3_1_rprelu2_shift_y_bias_fix[c_out],
				layer3_1_rprelu2_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer3_2 PG1 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(16, 544, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer3_2_PGConv1:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer3_2_conv1_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer3_2_bn1_weight_fix[c_out],
				layer3_2_bn3_weight_fix[c_out],
				layer3_2_bn1_bias_fix[c_out],
				layer3_2_bn3_bias_fix[c_out],
				layer3_2_rprelu1_shift_x_bias_fix[c_out],
				layer3_2_rprelu1_shift_y_bias_fix[c_out],
				layer3_2_rprelu1_prelu_weight_fix[c_out],


				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}

	////////////////////////////////////////////////
	//////////// layer3_2 PG2 /////////////////////
	quant_and_pack(out_buf_0, msb_fmap, H_fmap_in, in_channels);
#ifndef __SYNTHESIS__
	hls_check_layer_entry(17, 608, msb_fmap, H_fmap_in, in_channels);
#endif
	LOOP_layer3_2_PGConv2:
	for (int c_out = 0; c_out < out_channels/OUT_CHANNEL_PARALLELISM; c_out ++) {
		int c_in = 0;
		bool lsb_active = pg_conv3x3_tile(
				msb_fmap[c_in], msb_fmap[(c_in+1)%CHANNEL_IN], conv_weight_all[conv_weight_ptr],
				out_buf_t0, out_buf_t1,
				layer3_2_conv2_threshold_fix[c_out],
				c_in, in_channels, H_fmap_out, true
		);
		conv_weight_ptr += 1;
		bn_relu_shortcut(
				out_buf_0, out_buf_t0, out_buf_t1,

				layer3_2_bn2_weight_fix[c_out],
				layer3_2_bn4_weight_fix[c_out],
				layer3_2_bn2_bias_fix[c_out],
				layer3_2_bn4_bias_fix[c_out],
				layer3_2_rprelu2_shift_x_bias_fix[c_out],
				layer3_2_rprelu2_shift_y_bias_fix[c_out],
				layer3_2_rprelu2_prelu_weight_fix[c_out],

				stride, c_out, H_fmap_out, out_channels, lsb_active
		);
	}


    /* Initialize the buffers for pooling and FC layer  */
	FIX_32_10 pool_out_buf[64];
	FIX_32_10 linear_out_buf[10];
	pool_out_buf_init:
	for (int i = 0; i < 64; i ++){
		pool_out_buf[i] = 0;
	}

	linear_out_buf_init:
	for (int i = 0; i < 10; i ++){
		linear_out_buf[i] = 0;
	}


	avgpool_8x8(out_buf_0, pool_out_buf);
#ifndef __SYNTHESIS__
    if (hls_debug_log) {
        cout << "Hardware: Executing AvgPool and FC" << endl;
    }
#endif

	matmul(pool_out_buf, linear_weight_fix, linear_bias_fix, linear_out_buf);

    write_output:
	for(int i=0; i<10; i++){
		output[i] = linear_out_buf[i];
	}

#ifndef __SYNTHESIS__
    assert(sim_msb_tile_calls == 45);
#ifdef KEEP_CONV1_LSB
    assert(sim_lsb_conv1_calls == 3);
    assert(sim_lsb_conv1_skipped_calls == 0);
#else
    assert(sim_lsb_conv1_calls == 0);
    assert(sim_lsb_conv1_skipped_calls == 3);
#endif
#ifdef BASELINE_NO_GATE
    assert(sim_lsb_gated_calls == 42);
    assert(sim_lsb_skipped_calls == 0);
#ifdef KEEP_CONV1_LSB
    assert(sim_lsb_tile_calls == 45);
#else
    assert(sim_lsb_tile_calls == 42);
#endif
    if (hls_debug_log) {
        cout << "BASELINE_NO_GATE: zero gate_mask reads (constant-false gate path)" << endl;
        cout << "Tile calls (per out_tile, in_group): msb=" << sim_msb_tile_calls
             << " lsb=" << sim_lsb_tile_calls
             << " (conv1=" << sim_lsb_conv1_calls
             << " conv1_skipped=" << sim_lsb_conv1_skipped_calls
             << " gated=" << sim_lsb_gated_calls
             << " gated_skipped=" << sim_lsb_skipped_calls << ")" << endl;
    }
#else
    assert(gate_idx == 672);
    assert((enabled_gates_count - sim_prev_enabled) == kExpectedLayerOn[17]);
    assert(enabled_gates_count == 106);
#ifdef STATIC_GATES
#ifdef KEEP_CONV1_LSB
    assert(sim_lsb_tile_calls == 31);
#else
    assert(sim_lsb_tile_calls == 28);
#endif
    assert(sim_lsb_gated_calls == 28);
    assert(sim_lsb_skipped_calls == 14);
#else
#ifdef KEEP_CONV1_LSB
    assert(sim_lsb_tile_calls == 45);
#else
    assert(sim_lsb_tile_calls == 42);
#endif
    assert(sim_lsb_gated_calls == 42);
    assert(sim_lsb_skipped_calls == 0);
#endif
    if (hls_debug_log) {
        cout << "Total LSB masks used (enabled): " << enabled_gates_count << " / " << gate_idx << endl;
        cout << "Tile calls (per out_tile, in_group): msb=" << sim_msb_tile_calls
             << " lsb=" << sim_lsb_tile_calls
             << " (conv1=" << sim_lsb_conv1_calls
             << " conv1_skipped=" << sim_lsb_conv1_skipped_calls
             << " gated=" << sim_lsb_gated_calls
             << " gated_skipped=" << sim_lsb_skipped_calls << ")" << endl;
    }
#endif
#endif

}
