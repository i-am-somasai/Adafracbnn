############################################################
## This file is generated automatically by Vivado HLS.
## Please DO NOT edit it.
## Copyright (C) 1986-2019 Xilinx, Inc. All Rights Reserved.
############################################################
open_project bnn.prj
set_top FracNet_T
add_files weights_fracnet_64.h
add_files typedefs.h
add_files pgconv.h
add_files layer.h
add_files dimension_def.h
add_files conv_weights.h
add_files gate_mask.h
add_files gate_mask.cc
add_files bnn_tiled.cc
add_files bnn.h
#add_files -tb weights_tb.h -cflags "-Wno-unknown-pragmas" -csimflags "-Wno-unknown-pragmas"
#add_files -tb tb.cc -cflags "-Wno-unknown-pragmas" -csimflags "-Wno-unknown-pragmas"
#add_files -tb bin/labels.bin -cflags "-Wno-unknown-pragmas" -csimflags "-Wno-unknown-pragmas"
#add_files -tb bin/conv1_input.bin -cflags "-Wno-unknown-pragmas" -csimflags "-Wno-unknown-pragmas"
open_solution "solution1"
set_part {xczu3eg-sbva484-1-e}
create_clock -period 4 -name default
config_sdx -target none
config_export -format ip_catalog -rtl verilog -vivado_optimization_level 2 -vivado_phys_opt place -vivado_report_level 0
set_clock_uncertainty 12.5%
#csim_design -clean -O
csynth_design
#cosim_design -O -trace_level all
# Attempt standard export_design
puts "\n=== Initial IP Packaging Attempt ==="
if {[catch {export_design -rtl verilog -format ip_catalog} err]} {
    # export_design FAILED — check if it's the known Y2K22 bug
    if {[string match "*bad lexical cast*" $err]} {
        puts "\n------------------------------------------------------------"
        puts "WARNING: Caught expected Y2K22 bug (timestamp overflow)."
        puts "This is a known issue with Vivado HLS versions < 2022.1."
        puts "Attempting to recover by patching the IP packaging script..."
        puts "------------------------------------------------------------\n"
    } else {
        puts "Standard export_design failed: $err"
    }

    # Define paths
    set solution_path "bnn.prj/solution1/impl/ip"
    set ippack_script "run_ippack.tcl"
    set full_script_path [file join $solution_path $ippack_script]

    if {[file exists $full_script_path]} {
        puts "Patching $ippack_script manually..."

        # Read file
        set fin [open $full_script_path r]
        set data [read $fin]
        close $fin

        # Fix 1: Cap the Revision value to 32-bit signed int max
        set fix_count [regsub -all {set Revision\s+"[0-9]+"} $data {set Revision    "2147483647"} data]
        if {$fix_count > 0} {
            puts "  Applied fix: Revision capped to 2147483647"
        }

        # Fix 2: Shorten IP name to avoid long-name issues
        regsub -all {set IPName\s+"[^"]+"} $data "set IPName \"FracNet\"" data
        regsub -all {set sdx_kernel_name\s+"[^"]+"} $data "set sdx_kernel_name \"FracNet\"" data
        puts "  Applied fix: Shortened IP name to FracNet"

        # Write back
        set fout [open $full_script_path w]
        puts $fout $data
        close $fout

        puts "File patched. Attempting to execute run_ippack.tcl manually..."

        # Try to find Vivado executable path
        set is_windows [expr {$tcl_platform(platform) == "windows"}]
        set vivado_bin "vivado"
        
        if {$is_windows} {
            set vivado_bin "vivado.bat"
            if {[info exists ::env(XILINX_VIVADO)]} {
                set potential_bin [file join $::env(XILINX_VIVADO) "bin" "vivado.bat"]
                if {[file exists $potential_bin]} {
                    set vivado_bin $potential_bin
                }
            } elseif {[file exists "C:/Xilinx/Vivado/2019.2/bin/vivado.bat"]} {
                set vivado_bin "C:/Xilinx/Vivado/2019.2/bin/vivado.bat"
            }
        } else {
            # Linux logic
            if {[info exists ::env(XILINX_VIVADO)]} {
                set potential_bin [file join $::env(XILINX_VIVADO) "bin" "vivado"]
                if {[file exists $potential_bin]} {
                    set vivado_bin $potential_bin
                }
            }
        }

        puts "Using Vivado binary: $vivado_bin"

        # Change dir to where the script is
        set cwd [pwd]
        cd $solution_path

        # Execute Vivado in batch mode on the patched script
        set exec_cmd [list $vivado_bin -mode batch -source $ippack_script]
        if {$is_windows} {
            set exec_cmd [concat cmd /c $exec_cmd]
        }

        if {[catch {exec {*}$exec_cmd} result]} {
            puts "Manual Vivado run failed: $result"
            puts "\n------------------------------------------------------------"
            puts "TROUBLESHOOTING:"
            puts "If the above failed with a DLL error, try running this command manually in a new terminal:"
            if {$is_windows} {
                puts "cd [file nativename [file join $cwd $solution_path]]"
            } else {
                puts "cd [file join $cwd $solution_path]"
            }
            puts "vivado -mode batch -source $ippack_script"
            puts "------------------------------------------------------------\n"
            cd $cwd
            exit 1
        } else {
            puts "Manual Vivado run succeeded!"
            puts [string range $result end-500 end]
        }
        cd $cwd

    } else {
        puts "ERROR: Could not find $ippack_script in $solution_path. Export likely failed before generating it."
        exit 1
    }
} else {
    puts "IP packaging succeeded on first try!"
}

# Verify success by checking for the generated IP ZIP file
set ip_zip "bnn.prj/solution1/impl/ip/xilinx_com_hls_FracNet_1_0.zip"
if {[file exists $ip_zip]} {
    puts "\n============================================================"
    puts "SUCCESS: IP Generation COMPLETED SUCCESSFULLY!"
    puts "Generated IP: $ip_zip"
    puts "============================================================\n"
} else {
    puts "\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
    puts "ERROR: IP Generation FAILED."
    puts "Could not find expected IP file: $ip_zip"
    puts "Please check the logs above for details."
    puts "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
    exit 1
}

exit
