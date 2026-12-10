# --- Project Variables ---
VHLS_PATH := $(dir $(shell which vivado_hls))/..
VHLS_INC ?= ${VHLS_PATH}/include
CFLAGS = -g -I${VHLS_INC}

# --- Standard Targets ---
.PHONY: all csim syn vivado_syn vivado_prj clean help

all: csim syn vivado_syn

help:
	@echo "Available targets:"
	@echo "  make csim       - Run C Simulation (csim.tcl)"
	@echo "  make syn        - Run HLS C Synthesis (syn.tcl)"
	@echo "  make vivado_syn - Run Vivado RTL Synthesis (vivado_syn.tcl)"
	@echo "  make vivado_prj - Packaging IP and Creating Bitstream (bitstream script)"
	@echo "  make all        - Run csim, syn, and vivado_syn in sequence"
	@echo "  make clean      - Clean project files and logs"

csim:
	@echo ">>> Running C Simulation..."
	vivado_hls -f csim.tcl

syn:
	@echo ">>> Running HLS Synthesis..."
	vivado_hls -f syn.tcl

vivado_syn:
	@echo ">>> Running Vivado RTL Synthesis..."
	vivado -mode batch -source vivado_syn.tcl

vivado_prj:
	@echo ">>> Creating Vivado Project and Bitstream..."
	cp ./bitstream_prepare/design_1_wrapper.v ./bnn.prj/solution1/impl/ip/
	cp ./bitstream_prepare/FracNet-CIFAR10.tcl ./bnn.prj/solution1/impl/ip/
	cd ./bnn.prj/solution1/impl/ip/; vivado -mode tcl -source FracNet-CIFAR10.tcl

clean:
	rm -rf bnn.prj *.log *.jou reports vitis_hls.log