open_project bnn_golden.prj
set_top FracNet_T
set extra_cflags "-Wno-unknown-pragmas -O3"
if {[info exists ::env(HLS_CFLAGS)]} {
    set extra_cflags "$extra_cflags $::env(HLS_CFLAGS)"
}
add_files weights_fracnet_64.h
add_files typedefs.h
add_files pgconv.h
add_files layer.h
add_files dimension_def.h
add_files conv_weights.h
add_files gate_mask.h
add_files gate_mask.cc -cflags $extra_cflags
add_files bnn_tiled.cc -cflags $extra_cflags
add_files bnn.h
add_files -tb tb_golden.cc -cflags $extra_cflags -csimflags $extra_cflags

open_solution "solution1"
set_part {xczu3eg-sbva484-1-e}
create_clock -period 4 -name default
set_clock_uncertainty 12.5%

set tb_argv ""
if {[info exists ::env(TB_ARGV)]} {
    set tb_argv $::env(TB_ARGV)
}
csim_design -clean -O -ldflags "-B/usr/bin" -argv $tb_argv
exit
