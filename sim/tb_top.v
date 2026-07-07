// ============================================================================
// tb_top.v - top-level UART integration testbench for top.v
//
// Drives real 8N1 serial bits into uart_rxd (128 bytes = 64 int16 big-endian,
// high byte first), waits for the classifier, then decodes the 1-byte serial
// reply on uart_txd and checks {6'b0, class} against expected.hex.
//
// UART timing is scaled down (CLKS_PER_BIT = 16) so the serial sim is fast;
// the RTL logic is identical to the 100 MHz / 115200 build.
// Pure functional check of the WHOLE chain: uart_rx -> FSM -> knn_classifier
// -> uart_tx. Requires proto_rom.hex / queries.hex / expected.hex / params.vh
// from gen_vectors.py in the run directory.
// ============================================================================
`timescale 1ns/1ps

module tb_top;
`include "params.vh"

    // Scaled UART timing for fast simulation
    localparam SIM_CLK  = 1_000_000;
    localparam SIM_BAUD = 62_500;
    localparam CLKS_PER_BIT = SIM_CLK / SIM_BAUD;   // 16

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg  uart_rxd = 1;     // idle high
    wire uart_txd;
    wire [7:0] led;

    wire lcd_rs, lcd_rw, lcd_e;
    wire [3:0] lcd_db;

    top #(.CLK_FREQ(SIM_CLK), .BAUD(SIM_BAUD)) dut (
        .clk(clk), .rst(rst),
        .uart_rxd(uart_rxd), .uart_txd(uart_txd),
        .led(led),
        .lcd_rs(lcd_rs), .lcd_rw(lcd_rw), .lcd_e(lcd_e), .lcd_db(lcd_db)
    );

    // Test vectors
    reg signed [15:0] queries  [0:N_QUERY*N_FEAT-1];
    reg        [3:0]  expected [0:N_QUERY-1];

    integer q, j, errors;
    reg [7:0] rx_byte;

    // ---- drive one 8N1 byte into uart_rxd, LSB first ----
    task uart_send_byte(input [7:0] b);
        integer i;
        begin
            uart_rxd = 1'b0;                                   // start bit
            repeat (CLKS_PER_BIT) @(posedge clk);
            for (i = 0; i < 8; i = i + 1) begin               // data, LSB first
                uart_rxd = b[i];
                repeat (CLKS_PER_BIT) @(posedge clk);
            end
            uart_rxd = 1'b1;                                   // stop bit
            repeat (CLKS_PER_BIT) @(posedge clk);
        end
    endtask

    // ---- decode one 8N1 byte from uart_txd, LSB first ----
    task uart_get_byte(output [7:0] b);
        integer i;
        begin
            @(negedge uart_txd);                              // start-bit edge
            repeat (CLKS_PER_BIT + CLKS_PER_BIT/2) @(posedge clk);  // -> center of data0
            for (i = 0; i < 8; i = i + 1) begin
                b[i] = uart_txd;
                repeat (CLKS_PER_BIT) @(posedge clk);
            end
        end
    endtask

    initial begin
        $readmemh("queries.hex",  queries);
        $readmemh("expected.hex", expected);

        errors = 0;
        repeat (4) @(posedge clk);
        rst = 0;
        repeat (4) @(posedge clk);

        for (q = 0; q < N_QUERY; q = q + 1) begin
            // 128 bytes: per feature high byte then low byte (big-endian)
            for (j = 0; j < N_FEAT; j = j + 1) begin
                uart_send_byte(queries[q*N_FEAT + j][15:8]);
                uart_send_byte(queries[q*N_FEAT + j][7:0]);
            end

            uart_get_byte(rx_byte);                           // {6'b0, class}

            if (rx_byte[1:0] !== expected[q][1:0] || rx_byte[7:2] !== 6'b0) begin
                errors = errors + 1;
                $display("  MISMATCH q=%0d  reply=%02h (class %0d)  expected class %0d",
                         q, rx_byte, rx_byte[1:0], expected[q]);
            end else begin
                $display("  ok       q=%0d  reply=%02h  class=%0d", q, rx_byte, rx_byte[1:0]);
            end
        end

        if (errors == 0)
            $display("\nPASS: all %0d UART round-trips match NumPy L1 1-NN.", N_QUERY);
        else
            $display("\nFAIL: %0d / %0d mismatches.", errors, N_QUERY);
        $finish;
    end

    initial begin
        #500_000_000;
        $display("TIMEOUT");
        $finish;
    end
endmodule
