set_context patterns -scan
read_cell_library ../library/sky130/sky130_scan.atpglib
set_tsdb_output_directory ./tsdb_edt
read_design conv2d_top -design_id gate2 -verbose
set_current_design conv2d_top
set_current_mode edt_stuck
report_dft_signals
import_scan_mode edt_mode
report_core_descriptions
report_clocks
report_static_dft_signal_settings
set_system_mode analysis
add_processors localhost:4
create_patterns
report_statistics -detailed_analysis
report_scan_volume
write_tsdb_data -replace
write_patterns patterns_edt/conv2d_edt_stuck_parallel.v -verilog -parallel -replace -scan
set_pattern_filtering -sample_per_type 2
write_patterns patterns_edt/conv2d_edt_stuck_serial.v -verilog -serial -replace
set spec [create_pattern_spec -replace -testbench_files {patterns_edt/conv2d_edt_stuck_parallel.v patterns_edt/conv2d_edt_stuck_serial.v}]
process_patterns_spec
set_simulation_library_sources -v ../library/sky130/primitives.v -v ../library/sky130/sky130_fd_sc_hd.v
run_testbench_simulations -compilation_macro_definitions {FUNCTIONAL UNIT_DELAY=#1}
exit -force
