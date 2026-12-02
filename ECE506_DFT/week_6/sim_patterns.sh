#!/bin/bash
# Simulate the Tessent stuck-at parallel pattern testbench in Questa 2024.2 (run from the folder holding tsdb_outdir, patterns, work)
source ~/.bashrc
rm -rf work_stuck && vlib work_stuck
vlog -quiet -work work_stuck '+define+FUNCTIONAL' '+define+UNIT_DELAY=#1' ../library/sky130/primitives.v ../library/sky130/sky130_fd_sc_hd.v tsdb_outdir/dft_inserted_designs/conv2d_top_gate.dft_inserted_design/conv2d_top.vg patterns/conv2d_stuck_parallel.v
cd patterns && vsim -c -lib ../work_stuck conv2d_top_conv2d_stuck_parallel_v_ctl -do "run -all; quit -f" > ../logs/sim_patterns.log 2>&1
