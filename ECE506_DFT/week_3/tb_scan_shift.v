`timescale 1ns/1ps
module tb;
  localparam N = 300;
  reg clk = 0, rst = 0, scan_en = 1;
  reg [3:0] ts_si = 0;
  wire [3:0] ts_so;
  reg [N-1:0] b [0:3];
  integer L [0:3];
  integer i, c, p, chk, err;
  conv2d_top dut(
    .clk(clk),
    .rst(rst),
    .\s_axil_awaddr[0] (1'b0),
    .\s_axil_awaddr[1] (1'b0),
    .\s_axil_awaddr[2] (1'b0),
    .\s_axil_awaddr[3] (1'b0),
    .\s_axil_awaddr[4] (1'b0),
    .\s_axil_awaddr[5] (1'b0),
    .\s_axil_awaddr[6] (1'b0),
    .\s_axil_awaddr[7] (1'b0),
    .\s_axil_awaddr[8] (1'b0),
    .\s_axil_awaddr[9] (1'b0),
    .\s_axil_awaddr[10] (1'b0),
    .\s_axil_awaddr[11] (1'b0),
    .\s_axil_awaddr[12] (1'b0),
    .\s_axil_awaddr[13] (1'b0),
    .\s_axil_awaddr[14] (1'b0),
    .\s_axil_awaddr[15] (1'b0),
    .\s_axil_awaddr[16] (1'b0),
    .\s_axil_awaddr[17] (1'b0),
    .\s_axil_awaddr[18] (1'b0),
    .\s_axil_awaddr[19] (1'b0),
    .\s_axil_awaddr[20] (1'b0),
    .\s_axil_awaddr[21] (1'b0),
    .\s_axil_awaddr[22] (1'b0),
    .\s_axil_awaddr[23] (1'b0),
    .\s_axil_awaddr[24] (1'b0),
    .\s_axil_awaddr[25] (1'b0),
    .\s_axil_awaddr[26] (1'b0),
    .\s_axil_awaddr[27] (1'b0),
    .\s_axil_awaddr[28] (1'b0),
    .\s_axil_awaddr[29] (1'b0),
    .\s_axil_awaddr[30] (1'b0),
    .\s_axil_awaddr[31] (1'b0),
    .s_axil_awvalid (1'b0),
    .\s_axil_wdata[0] (1'b0),
    .\s_axil_wdata[1] (1'b0),
    .\s_axil_wdata[2] (1'b0),
    .\s_axil_wdata[3] (1'b0),
    .\s_axil_wdata[4] (1'b0),
    .\s_axil_wdata[5] (1'b0),
    .\s_axil_wdata[6] (1'b0),
    .\s_axil_wdata[7] (1'b0),
    .\s_axil_wdata[8] (1'b0),
    .\s_axil_wdata[9] (1'b0),
    .\s_axil_wdata[10] (1'b0),
    .\s_axil_wdata[11] (1'b0),
    .\s_axil_wdata[12] (1'b0),
    .\s_axil_wdata[13] (1'b0),
    .\s_axil_wdata[14] (1'b0),
    .\s_axil_wdata[15] (1'b0),
    .\s_axil_wdata[16] (1'b0),
    .\s_axil_wdata[17] (1'b0),
    .\s_axil_wdata[18] (1'b0),
    .\s_axil_wdata[19] (1'b0),
    .\s_axil_wdata[20] (1'b0),
    .\s_axil_wdata[21] (1'b0),
    .\s_axil_wdata[22] (1'b0),
    .\s_axil_wdata[23] (1'b0),
    .\s_axil_wdata[24] (1'b0),
    .\s_axil_wdata[25] (1'b0),
    .\s_axil_wdata[26] (1'b0),
    .\s_axil_wdata[27] (1'b0),
    .\s_axil_wdata[28] (1'b0),
    .\s_axil_wdata[29] (1'b0),
    .\s_axil_wdata[30] (1'b0),
    .\s_axil_wdata[31] (1'b0),
    .\s_axil_wstrb[0] (1'b0),
    .\s_axil_wstrb[1] (1'b0),
    .\s_axil_wstrb[2] (1'b0),
    .\s_axil_wstrb[3] (1'b0),
    .s_axil_wvalid (1'b0),
    .s_axil_bready (1'b0),
    .\s_axil_araddr[0] (1'b0),
    .\s_axil_araddr[1] (1'b0),
    .\s_axil_araddr[2] (1'b0),
    .\s_axil_araddr[3] (1'b0),
    .\s_axil_araddr[4] (1'b0),
    .\s_axil_araddr[5] (1'b0),
    .\s_axil_araddr[6] (1'b0),
    .\s_axil_araddr[7] (1'b0),
    .\s_axil_araddr[8] (1'b0),
    .\s_axil_araddr[9] (1'b0),
    .\s_axil_araddr[10] (1'b0),
    .\s_axil_araddr[11] (1'b0),
    .\s_axil_araddr[12] (1'b0),
    .\s_axil_araddr[13] (1'b0),
    .\s_axil_araddr[14] (1'b0),
    .\s_axil_araddr[15] (1'b0),
    .\s_axil_araddr[16] (1'b0),
    .\s_axil_araddr[17] (1'b0),
    .\s_axil_araddr[18] (1'b0),
    .\s_axil_araddr[19] (1'b0),
    .\s_axil_araddr[20] (1'b0),
    .\s_axil_araddr[21] (1'b0),
    .\s_axil_araddr[22] (1'b0),
    .\s_axil_araddr[23] (1'b0),
    .\s_axil_araddr[24] (1'b0),
    .\s_axil_araddr[25] (1'b0),
    .\s_axil_araddr[26] (1'b0),
    .\s_axil_araddr[27] (1'b0),
    .\s_axil_araddr[28] (1'b0),
    .\s_axil_araddr[29] (1'b0),
    .\s_axil_araddr[30] (1'b0),
    .\s_axil_araddr[31] (1'b0),
    .s_axil_arvalid (1'b0),
    .s_axil_rready (1'b0),
    .scan_en(scan_en),
    .ts_si(ts_si),
    .ts_so(ts_so)
  );
  always #5 clk = ~clk;
  initial begin
    L[0]=95; L[1]=95; L[2]=94; L[3]=94; chk=0; err=0;
    for (c=0;c<4;c=c+1) for (i=0;i<N;i=i+1) b[c][i] = $random;
    ts_si = {b[3][0], b[2][0], b[1][0], b[0][0]};
    for (p=0;p<N;p=p+1) begin
      @(posedge clk); #2;
      for (c=0;c<4;c=c+1) if (p >= L[c]) begin
        chk = chk + 1;
        if (ts_so[c] !== b[c][p-L[c]]) err = err + 1;
      end
      @(negedge clk);
      if (p+1 < N) ts_si = {b[3][p+1], b[2][p+1], b[1][p+1], b[0][p+1]};
    end
    $display("SCAN SHIFT TEST: %0d comparisons, %0d errors -> %s", chk, err, (err==0) ? "PASS" : "FAIL");
    $finish;
  end
endmodule
