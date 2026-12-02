set_context patterns -scan
read_cell_library ../library/sky130/sky130_scan.atpglib
set_tsdb_output_directory ./tsdb_outdir
read_design conv2d_top -design_id gate -verbose
set_current_design conv2d_top
set_current_mode stuck_test
import_scan_mode basic
set_system_mode analysis
report_scan_chains
exit
