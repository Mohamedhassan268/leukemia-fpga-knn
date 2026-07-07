// ============================================================================
// tb_knn.v - self-checking testbench for knn_classifier.v
//
// Loads proto_rom.hex (via the DUT's own $readmemh), then for each query in
// queries.hex: writes 64 features, pulses start, waits for done, and compares
// pred_class against expected.hex (computed in NumPy with the same L1/argmin
// semantics). Passes only if EVERY query matches.
// ============================================================================
`timescale 1ns/1ps

module tb_knn;
`include "params.vh"

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;   // 100 MHz

    reg               feat_wr_en   = 0;
    reg  [5:0]        feat_wr_addr = 0;
    reg signed [15:0] feat_wr_data = 0;
    reg               start = 0;
    wire              done;
    wire [1:0]        pred_class;

    knn_classifier dut (
        .clk(clk), .rst(rst),
        .feat_wr_en(feat_wr_en), .feat_wr_addr(feat_wr_addr), .feat_wr_data(feat_wr_data),
        .start(start), .done(done), .pred_class(pred_class)
    );

    // Test vectors
    reg signed [15:0] queries  [0:N_QUERY*N_FEAT-1];
    reg        [3:0]  expected [0:N_QUERY-1];

    integer q, j, errors;

    initial begin
        $readmemh("queries.hex",  queries);
        $readmemh("expected.hex", expected);

        errors = 0;
        // release reset
        repeat (4) @(posedge clk);
        rst = 0;
        @(posedge clk);

        for (q = 0; q < N_QUERY; q = q + 1) begin
            // write 64 features
            for (j = 0; j < N_FEAT; j = j + 1) begin
                @(posedge clk);
                feat_wr_en   <= 1;
                feat_wr_addr <= j[5:0];
                feat_wr_data <= queries[q*N_FEAT + j];
            end
            @(posedge clk);
            feat_wr_en <= 0;

            // pulse start
            @(posedge clk); start <= 1;
            @(posedge clk); start <= 0;

            // wait for done
            wait (done == 1);
            @(posedge clk);

            if (pred_class !== expected[q][1:0]) begin
                errors = errors + 1;
                $display("  MISMATCH q=%0d  hw=%0d  expected=%0d", q, pred_class, expected[q]);
            end else begin
                $display("  ok       q=%0d  class=%0d", q, pred_class);
            end
        end

        if (errors == 0)
            $display("\nPASS: all %0d queries match NumPy L1 1-NN.", N_QUERY);
        else
            $display("\nFAIL: %0d / %0d mismatches.", errors, N_QUERY);
        $finish;
    end

    // safety timeout (sized for the full 640-query real set: ~68 us/query)
    initial begin
        #500_000_000;
        $display("TIMEOUT");
        $finish;
    end
endmodule
