set_context patterns -scan
read_cell_library ../library/sky130/sky130_scan.atpglib
set_tsdb_output_directory ./tsdb_outdir
read_design conv2d_top -design_id gate -verbose
set_current_design conv2d_top
set_current_mode stuck_test
import_scan_mode basic
set_system_mode analysis
add_processors localhost:4
create_patterns
report_statistics -detailed_analysis
report_scan_volume
write_tsdb_data -replace
write_patterns patterns/conv2d_stuck_parallel.v -verilog -parallel -replace -scan
set_pattern_filtering -sample_per_type 2
write_patterns patterns/conv2d_stuck_serial.v -verilog -serial -replace
exit
