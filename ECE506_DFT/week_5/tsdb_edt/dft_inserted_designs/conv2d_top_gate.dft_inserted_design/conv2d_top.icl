//-------------------------------------------------
//  File created by: Tessent Shell
//          Version: 2026.1-p1
//       Created on: Mon Nov 30 22:59:45 PST 2026
//-------------------------------------------------


Module conv2d_top {
   // Created by ICL extraction
   ClockPort clk {
      Attribute tessent_clock_domain_labels = "clk clk";
      Attribute tessent_clock_periods = "all 10.00ns";
   }
   CaptureEnPort ijtag_ce;
   ResetPort ijtag_reset {
      ActivePolarity 0;
   }
   ShiftEnPort ijtag_se;
   SelectPort ijtag_sel;
   ScanInPort ijtag_si;
   ScanOutPort ijtag_so {
      Source conv2d_top_gate_tessent_sib_sri_inst.ijtag_so;
   }
   TCKPort ijtag_tck;
   UpdateEnPort ijtag_ue;
   ScanInterface ijtag {
      Port ijtag_ce;
      Port ijtag_reset;
      Port ijtag_se;
      Port ijtag_sel;
      Port ijtag_si;
      Port ijtag_so;
      Port ijtag_tck;
      Port ijtag_ue;
   }
   Attribute tessent_design_format = "verilog_2001";
   Attribute test_setup_procfile = "";
   Attribute forced_low_input_port_list = "{rst}";
   Attribute icl_extraction_date = "Mon Nov 30 22:59:45 PST 2026";
   Attribute created_by_tessent_icl_extract = "true";
   Attribute tessent_design_id = "gate";
   Attribute tessent_design_level = "physical_block";
   Attribute tessent_is_physical_module = "true";
   Instance conv2d_top_gate_tessent_edt_c1_inst Of 
       conv2d_top_gate_tessent_edt_c1 {
      InputPort edt_bypass = conv2d_top_gate_tessent_edt_c1_tdr_inst.edt_bypass;
      Attribute tessent_design_instance = "conv2d_top_gate_tessent_edt_c1_inst";
   }
   Instance conv2d_top_gate_tessent_edt_c1_tdr_inst Of 
       conv2d_top_gate_tessent_edt_c1_tdr {
      InputPort ijtag_reset = ijtag_reset;
      InputPort ijtag_sel = conv2d_top_gate_tessent_sib_edt_inst.ijtag_to_sel;
      InputPort ijtag_si = ijtag_si;
      InputPort ijtag_ce = ijtag_ce;
      InputPort ijtag_se = ijtag_se;
      InputPort ijtag_ue = ijtag_ue;
      InputPort ijtag_tck = ijtag_tck;
      Attribute tessent_design_instance = 
          "conv2d_top_gate_tessent_edt_c1_tdr_inst";
   }
   Instance conv2d_top_gate_tessent_sib_edt_inst Of 
       conv2d_top_gate_tessent_sib_edt {
      InputPort ijtag_reset = ijtag_reset;
      InputPort ijtag_sel = conv2d_top_gate_tessent_sib_sri_inst.ijtag_to_sel;
      InputPort ijtag_si = ijtag_si;
      InputPort ijtag_ce = ijtag_ce;
      InputPort ijtag_se = ijtag_se;
      InputPort ijtag_ue = ijtag_ue;
      InputPort ijtag_tck = ijtag_tck;
      InputPort ijtag_from_so = conv2d_top_gate_tessent_edt_c1_tdr_inst.ijtag_so;

      Attribute tessent_design_instance = "conv2d_top_gate_tessent_sib_edt_inst";

   }
   Instance conv2d_top_gate_tessent_sib_sri_inst Of 
       conv2d_top_gate_tessent_sib_sri {
      InputPort ijtag_reset = ijtag_reset;
      InputPort ijtag_sel = ijtag_sel;
      InputPort ijtag_si = ijtag_si;
      InputPort ijtag_ce = ijtag_ce;
      InputPort ijtag_se = ijtag_se;
      InputPort ijtag_ue = ijtag_ue;
      InputPort ijtag_tck = ijtag_tck;
      InputPort ijtag_from_so = conv2d_top_gate_tessent_sib_edt_inst.ijtag_so;
      Attribute tessent_design_instance = "conv2d_top_gate_tessent_sib_sri_inst";

   }
}

// instanced as conv2d_top.conv2d_top_gate_tessent_edt_c1_inst
Module conv2d_top_gate_tessent_edt_c1 {
   // ICL module read from source on or near line 17 of file '/u/saiganes/Hardware-for-AI-and-ML/ECE506_DFT/week_3/tsdb_edt/instruments/conv2d_top_gate_edt.instrument/conv2d_top_gate_tessent_edt_c1.icl'
   DataInPort edt_bypass {
      RefEnum OnOffTable;
      Attribute tessent_no_input_constraints = "on";
   }
   Attribute keep_active_during_scan_test = "true";
   Attribute tessent_instrument_type = "mentor::edt";
   Attribute tessent_signature = "b0027b557679b94050a791204881ecd5";
   Enum OnOffTable {
      off = 1'b0;
      on = 1'b1;
   }
}

// instanced as conv2d_top.conv2d_top_gate_tessent_edt_c1_tdr_inst
Module conv2d_top_gate_tessent_edt_c1_tdr {
   // ICL module read from source on or near line 17 of file '/u/saiganes/Hardware-for-AI-and-ML/ECE506_DFT/week_3/tsdb_edt/instruments/conv2d_top_gate_edt.instrument/conv2d_top_gate_tessent_edt_c1_tdr.icl'
   ResetPort ijtag_reset {
      ActivePolarity 0;
   }
   SelectPort ijtag_sel;
   ScanInPort ijtag_si;
   CaptureEnPort ijtag_ce;
   ShiftEnPort ijtag_se;
   UpdateEnPort ijtag_ue;
   TCKPort ijtag_tck;
   ScanOutPort ijtag_so {
      Source tdr[0];
   }
   DataOutPort edt_bypass {
      Source tdr[0];
      Attribute connection_rule_option = "allowed_no_destination";
      Attribute tessent_persistent_design_pin = 
          "{tessent_persistent_cell_edt_bypass/y}";
   }
   ScanInterface client {
      Port ijtag_si;
      Port ijtag_so;
      Port ijtag_sel;
      Port ijtag_tck;
      Port ijtag_reset;
      Port ijtag_ce;
      Port ijtag_se;
      Port ijtag_ue;
   }
   Attribute keep_active_during_scan_test = "true";
   Attribute tessent_use_in_dft_specification = "false";
   Attribute tessent_instrument_type = "mentor::ijtag_node";
   Attribute tessent_instrument_subtype = "tessent_tdr";
   Attribute tessent_signature = "f0f0aff709cb28c1fb614864de12256c";
   Attribute tessent_instrument_container = "conv2d_top_gate_edt";
   ScanRegister tdr[0:0] {
      ScanInSource ijtag_si;
      CaptureSource tdr[0:0];
      DefaultLoadValue 1'b0;
      ResetValue 1'b0;
   }
}

// instanced as conv2d_top.conv2d_top_gate_tessent_sib_edt_inst
Module conv2d_top_gate_tessent_sib_edt {
   // ICL module read from source on or near line 17 of file '/u/saiganes/Hardware-for-AI-and-ML/ECE506_DFT/week_3/tsdb_edt/instruments/conv2d_top_gate_ijtag.instrument/conv2d_top_gate_tessent_sib_edt.icl'
   ResetPort ijtag_reset {
      ActivePolarity 0;
   }
   SelectPort ijtag_sel;
   ScanInPort ijtag_si;
   CaptureEnPort ijtag_ce;
   ShiftEnPort ijtag_se;
   UpdateEnPort ijtag_ue;
   TCKPort ijtag_tck;
   ScanOutPort ijtag_so {
      Source sib;
   }
   ToSelectPort ijtag_to_sel {
      Attribute connection_rule_option = "allowed_no_destination";
   }
   ScanInPort ijtag_from_so {
      Attribute connection_rule_option = "allowed_no_source";
   }
   ScanInterface client {
      Port ijtag_si;
      Port ijtag_so;
      Port ijtag_sel;
      Port ijtag_tck;
      Port ijtag_reset;
      Port ijtag_se;
      Port ijtag_ce;
      Port ijtag_ue;
   }
   ScanInterface host {
      Port ijtag_from_so;
      Port ijtag_to_sel;
   }
   Attribute keep_active_during_scan_test = "true";
   Attribute tessent_use_in_dft_specification = "false";
   Attribute tessent_instrument_type = "mentor::ijtag_node";
   Attribute tessent_signature = "b2556ae659bb275a2c373592ad139e07";
   Attribute tessent_instrument_container = "conv2d_top_gate_ijtag";
   Attribute tessent_instrument_subtype = "sib";
   ScanRegister sib {
      ScanInSource scan_in_mux;
      CaptureSource sib;
      ResetValue 1'b0;
   }
   ScanMux scan_in_mux SelectedBy sib {
      1'b0 : ijtag_si;
      1'b1 : ijtag_from_so;
   }
}

// instanced as conv2d_top.conv2d_top_gate_tessent_sib_sri_inst
Module conv2d_top_gate_tessent_sib_sri {
   // ICL module read from source on or near line 17 of file '/u/saiganes/Hardware-for-AI-and-ML/ECE506_DFT/week_3/tsdb_edt/instruments/conv2d_top_gate_ijtag.instrument/conv2d_top_gate_tessent_sib_sri.icl'
   ResetPort ijtag_reset {
      ActivePolarity 0;
   }
   SelectPort ijtag_sel;
   ScanInPort ijtag_si;
   CaptureEnPort ijtag_ce;
   ShiftEnPort ijtag_se;
   UpdateEnPort ijtag_ue;
   TCKPort ijtag_tck;
   ScanOutPort ijtag_so {
      Source sib;
   }
   ToSelectPort ijtag_to_sel {
      Attribute connection_rule_option = "allowed_no_destination";
   }
   ScanInPort ijtag_from_so {
      Attribute connection_rule_option = "allowed_no_source";
   }
   ScanInterface client {
      Port ijtag_si;
      Port ijtag_so;
      Port ijtag_sel;
      Port ijtag_tck;
      Port ijtag_reset;
      Port ijtag_se;
      Port ijtag_ce;
      Port ijtag_ue;
   }
   ScanInterface host {
      Port ijtag_from_so;
      Port ijtag_to_sel;
   }
   Attribute keep_active_during_scan_test = "true";
   Attribute tessent_dft_function = "scan_resource_instrument_host";
   Attribute tessent_use_in_dft_specification = "false";
   Attribute tessent_instrument_type = "mentor::ijtag_node";
   Attribute tessent_signature = "48c1f1422af237e3b0443333bb1a7dd1";
   Attribute tessent_instrument_container = "conv2d_top_gate_ijtag";
   Attribute tessent_instrument_subtype = "sib";
   ScanRegister sib {
      ScanInSource scan_in_mux;
      CaptureSource sib;
      ResetValue 1'b0;
   }
   ScanMux scan_in_mux SelectedBy sib {
      1'b0 : ijtag_si;
      1'b1 : ijtag_from_so;
   }
}
