//--------------------------------------------------------------------------
//
//  Unpublished work. Copyright 2026 Siemens
//
//  This material contains trade secrets or otherwise confidential 
//  information owned by Siemens Industry Software Inc. or its affiliates 
//  (collectively, SISW), or its licensors. Access to and use of this 
//  information is strictly limited as set forth in the Customer's 
//  applicable agreements with SISW.
//
//--------------------------------------------------------------------------
//  File created by: Tessent Shell
//          Version: 2026.1-p1
//       Created on: Mon Nov 30 22:59:39 PST 2026
//--------------------------------------------------------------------------

     
module conv2d_top_gate_tessent_mux2 (
  input wire a,
  input wire b,
  input wire s,
  output wire y
);
 
assign y = (s) ? b : a;
    
endmodule
  
