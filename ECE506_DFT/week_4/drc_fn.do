set_context dft -scan -no_rtl -design_id gate
read_cell_library ../library/sky130/sky130_scan.atpglib
read_verilog synth/conv2d_top_m4_synth2.v
set_tsdb_output_directory ./tsdb_outdir_drc
set_current_design conv2d_top
add_clocks 0 clk
add_input_constraints rst -c0
set_system_mode analysis
report_flattener_rules FN1 -verbose
report_flattener_rules FN4 1
report_flattener_rules FN4 2
exit
