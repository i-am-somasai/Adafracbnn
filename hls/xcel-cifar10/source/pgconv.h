#ifndef PGCONV_H
#define PGCONV_H

#if defined(BASELINE_NO_GATE) && defined(STATIC_GATES)
#error "BASELINE_NO_GATE and STATIC_GATES are mutually exclusive"
#endif

#include "typedefs.h"
#include "dimension_def.h"
#ifndef BASELINE_NO_GATE
#include "gate_mask.h"   // 🔴 Adaptive PG gate mask
#endif
#include <iostream>

using namespace std;

#ifndef BASELINE_NO_GATE
// Forward declaration of global gate index (defined in bnn_tiled.cc)
extern int gate_idx;
extern int enabled_gates_count;
#endif
#ifndef __SYNTHESIS__
#undef NDEBUG
#include <cassert>
#include <cstdlib>
extern bool hls_debug_log;
extern int sim_msb_tile_calls;
extern int sim_lsb_tile_calls;
extern int sim_lsb_conv1_calls;
extern int sim_lsb_conv1_skipped_calls;
extern int sim_lsb_gated_calls;
extern int sim_lsb_skipped_calls;
#endif

// ------------------------------------------------------------------
// Popcount helper constants
// ------------------------------------------------------------------
const uint64 m1 = 6148914691236517205;
const uint64 m2 = 3689348814741910323;
const uint64 m4 = 1085102592571150095;

// ------------------------------------------------------------------
// 64-bit XNOR + popcount engine
// ------------------------------------------------------------------
inline uint8 compute_engine_64(uint64 b, uint64 w)
{
#pragma HLS latency max=1
    uint64 x = b ^ w;

    x -= (x >> 1) & m1;
    x = (x & m2) + ((x >> 2) & m2);
    x = (x + (x >> 4)) & m4;
    x += x >>  8;
    x += x >> 16;
    x += x >> 32;
    return (x & 0x7f);
}

/*
 * Binary convolutional layer
 * NOTE:
 * - MSB path always executes when switch_on = 1
 * - LSB path executes only when switch_on = 1
 */
void binary_conv3x3_tile(
        uint64 msb_inputs[WIDTH][WIDTH],
        const uint64 weights[OUT_CHANNEL_PARALLELISM][3][3],
        int16 msb_outputs[CHANNEL_OUT_T][WIDTH][WIDTH],

        int16 comparator[CHANNEL_OUT_T][WIDTH][WIDTH],
        const FIX_WT threshold[OUT_CHANNEL_PARALLELISM],
        bool switch_on[OUT_CHANNEL_PARALLELISM],

        int c_in,
        int in_channels,
        int H_fmap_out
)
{
#pragma HLS ARRAY_PARTITION variable=weights complete dim=1
#pragma HLS ARRAY_PARTITION variable=weights complete dim=2
#pragma HLS ARRAY_PARTITION variable=weights complete dim=3
#pragma HLS ARRAY_PARTITION variable=msb_outputs complete dim=1
#pragma HLS ARRAY_PARTITION variable=comparator complete dim=1
#pragma HLS ARRAY_PARTITION variable=threshold complete dim=1
#pragma HLS ARRAY_PARTITION variable=switch_on complete dim=1

    const FIX_WT msb_scale = 2.0 / 3.0;

    uint64 msb_line_buffer[2][WIDTH] = {0};
    uint64 msb_window_buffer[3][3] = {0};
#ifdef OPT_LB_PART
#pragma HLS ARRAY_PARTITION variable=msb_line_buffer complete dim=1
#pragma HLS RESOURCE variable=msb_line_buffer core=RAM_2P_LUTRAM
#else
#pragma HLS ARRAY_PARTITION variable=msb_line_buffer complete dim=0
#endif
#pragma HLS ARRAY_PARTITION variable=msb_window_buffer complete dim=0

    int16 msb_partial_out_feature[OUT_CHANNEL_PARALLELISM] = {0};
#pragma HLS ARRAY_PARTITION variable=msb_partial_out_feature complete dim=1

    for (int row = 0; row < H_fmap_out + 1; row++) {
        for (int col = 0; col < H_fmap_out + 1; col++) {
#pragma HLS PIPELINE

            // Update window buffers
            for (int i = 0; i < 3; i++) {
                msb_window_buffer[i][0] = msb_window_buffer[i][1];
                msb_window_buffer[i][1] = msb_window_buffer[i][2];
            }

            msb_window_buffer[0][2] = (msb_line_buffer[0][col]);
            msb_window_buffer[1][2] = (msb_line_buffer[0][col] = msb_line_buffer[1][col]);
            msb_window_buffer[2][2] = (msb_line_buffer[1][col] = msb_inputs[row][col]);

            // Load partial sums
            for (int channel_pt = 0; channel_pt < OUT_CHANNEL_PARALLELISM; channel_pt++) {
                if (c_in > 0)
                    msb_partial_out_feature[channel_pt] = msb_outputs[channel_pt][row][col];
                else
                    msb_partial_out_feature[channel_pt] = 0;
            }

            // Compute convolution
            for (int channel_pt = 0; channel_pt < OUT_CHANNEL_PARALLELISM; channel_pt++) {
                int16 msb_accumulation = 0;

#ifdef STATIC_GATES
                if (switch_on[channel_pt]) {
#else
                if (switch_on[channel_pt] || (msb_scale * comparator[channel_pt][row][col] > threshold[channel_pt])) {
#endif
                    for (int k_row = 0; k_row < 3; k_row++) {
                        for (int k_col = 0; k_col < 3; k_col++) {
                            int row_idx_pad = row - 2 + k_row;
                            int col_idx_pad = col - 2 + k_col;
                            if (row_idx_pad >= 0 && row_idx_pad < H_fmap_out &&
                                col_idx_pad >= 0 && col_idx_pad < H_fmap_out) {

                                uint64 msb_a = msb_window_buffer[k_row][k_col];
                                uint64 w = weights[channel_pt][k_row][k_col];
                                msb_accumulation += in_channels -
                                                   2 * compute_engine_64(msb_a, w);
                            }
                        }
                    }
                }

                msb_partial_out_feature[channel_pt] += msb_accumulation;
                
#ifndef __SYNTHESIS__
                if (row == 0 && col == 0 && channel_pt == 0) {
                     //cout << "Intermediate accumulation (row=0, col=0, ch=0): " << msb_accumulation
                     //     << " Partial sum: " << msb_partial_out_feature[channel_pt] << endl;
                }
#endif
            }

            // Write back
            for (int channel_pt = 0; channel_pt < OUT_CHANNEL_PARALLELISM; channel_pt++) {
                msb_outputs[channel_pt][row][col] = msb_partial_out_feature[channel_pt];
            }
        }
    }
}

// ------------------------------------------------------------------
// Precision-Gated (Adaptive PG) fractional convolution
// ------------------------------------------------------------------
inline bool pg_conv3x3_tile(
        uint64 msb_inputs[WIDTH][WIDTH],
        uint64 lsb_inputs[WIDTH][WIDTH],
        const uint64 weights[OUT_CHANNEL_PARALLELISM][3][3],
        int16 msb_outputs[CHANNEL_OUT_T][WIDTH][WIDTH],
        int16 lsb_outputs[CHANNEL_OUT_T][WIDTH][WIDTH],
        const FIX_WT threshold[OUT_CHANNEL_PARALLELISM],

        int c_in,
        int in_channels,
        int H_fmap_out,
        bool use_gate_mask
)
{
#pragma HLS INLINE
#pragma HLS ALLOCATION instances=binary_conv3x3_tile limit=1 function

    bool switch_on[OUT_CHANNEL_PARALLELISM];
#pragma HLS ARRAY_PARTITION variable=switch_on complete dim=1

    // --------------------------------------------------
    // Phase 1: MSB path (ALWAYS ON)
    // --------------------------------------------------
    for (int i = 0; i < OUT_CHANNEL_PARALLELISM; i++) {
#pragma HLS UNROLL
        switch_on[i] = 1;
    }

#ifndef __SYNTHESIS__
    sim_msb_tile_calls++;
#endif
    binary_conv3x3_tile(
        msb_inputs, weights, msb_outputs,
        lsb_outputs,    // comparator (unused here)
        threshold,
        switch_on,
        c_in, in_channels, H_fmap_out
    );

    // --------------------------------------------------
    // Phase 2: LSB path (Adaptive PG; Conv1 output unused by bn1 unless KEEP_CONV1_LSB)
    // --------------------------------------------------
#ifdef BASELINE_NO_GATE
    for (int i = 0; i < OUT_CHANNEL_PARALLELISM; i++) {
#pragma HLS UNROLL
#ifdef KEEP_CONV1_LSB
        switch_on[i] = use_gate_mask ? 0 : 1;
#else
        switch_on[i] = 0;
#endif
    }
#ifdef KEEP_CONV1_LSB
    const bool run_lsb = true;
#else
    const bool run_lsb = use_gate_mask;
#endif
#else
    bool any_gate_on = false;
    for (int i = 0; i < OUT_CHANNEL_PARALLELISM; i++) {
#pragma HLS UNROLL
        if (use_gate_mask) {
            bool pg_enable = (gate_mask[gate_idx % 672] > 0.5f);
#ifndef __SYNTHESIS__
            if (hls_debug_log) {
                std::cout << "gate[" << gate_idx << "] = " << gate_mask[gate_idx % 672] << " -> " << pg_enable << std::endl;
            }
#endif
            gate_idx++;
            if (pg_enable) {
                enabled_gates_count++;
                any_gate_on = true;
            }
            switch_on[i] = pg_enable ? 1 : 0;
        } else {
#ifdef KEEP_CONV1_LSB
            switch_on[i] = 1;
#else
            switch_on[i] = 0;
#endif
        }
    }

#ifdef STATIC_GATES
#ifdef KEEP_CONV1_LSB
    const bool run_lsb = use_gate_mask ? any_gate_on : true;
#else
    const bool run_lsb = use_gate_mask ? any_gate_on : false;
#endif
#else
#ifdef KEEP_CONV1_LSB
    const bool run_lsb = true;
#else
    const bool run_lsb = use_gate_mask;
#endif
#endif
#endif // BASELINE_NO_GATE

    if (run_lsb) {
#ifndef __SYNTHESIS__
        if (use_gate_mask) {
            sim_lsb_gated_calls++;
        } else {
            sim_lsb_conv1_calls++;
        }
        sim_lsb_tile_calls++;
#endif

        binary_conv3x3_tile(
            lsb_inputs, weights, lsb_outputs,
            msb_outputs,    // comparator (unused when switch_on=1)
            threshold,      // threshold (unused when switch_on=1)
            switch_on,
            c_in, in_channels, H_fmap_out
        );
    } else {
#ifndef __SYNTHESIS__
        if (use_gate_mask) {
            sim_lsb_skipped_calls++;
        } else {
            sim_lsb_conv1_skipped_calls++;
        }
        if (std::getenv("HLS_POISON_OUT_BUF_T1")) {
            for (int ch = 0; ch < CHANNEL_OUT_T; ch++) {
                for (int r = 0; r < WIDTH; r++) {
                    for (int c = 0; c < WIDTH; c++) {
                        lsb_outputs[ch][r][c] = (int16)0x5A5A;
                    }
                }
            }
        }
#endif
    }
    return run_lsb;
}

#endif // PGCONV_H
