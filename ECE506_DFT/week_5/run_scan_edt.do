set_context dft -scan -no_rtl -design_id gate2
read_cell_library ../library/sky130/sky130_scan.atpglib
read_verilog synth/conv2d_top_edt_synth.v
set_tsdb_output_directory ./tsdb_edt
read_design conv2d_top -design_id gate -no_hdl -verbose
set_current_design conv2d_top
set_design_level physical_block
add_clocks 0 clk
add_clocks 0 edt_clock
add_clocks 0 ijtag_tck
add_input_constraints rst -c0
set_system_mode analysis
report_clocks
report_scan_segments
add_scan_mode edt_mode -edt_instances conv2d_top_gate_tessent_edt_c1_inst -lockup_cell_type flop -si_lockup_cell_type flop -so_lockup_cell_type flop
analyze_scan_chains
report_scan_chains
insert_test_logic -verbose
report_scan_chains
write_design -output_file synth/conv2d_top_edt_scan.v -replace
exit -force
