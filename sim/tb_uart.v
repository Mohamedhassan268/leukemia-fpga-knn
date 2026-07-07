// ============================================================================
// tb_uart.v - UART loopback unit test (uart_tx.tx -> uart_rx.rx)
//
// Transmits a set of bytes through uart_tx, feeds the serial line straight into
// uart_rx, and checks the received byte equals what was sent. Isolates the UART
// pair from the classifier. Scaled timing (CLKS_PER_BIT = 16) for fast sim.
// ============================================================================
`timescale 1ns/1ps

module tb_uart;
    localparam SIM_CLK  = 1_000_000;
    localparam SIM_BAUD = 62_500;
    localparam N_BYTES  = 16;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    // TX side
    reg  [7:0] tx_data = 0;
    reg        tx_start = 0;
    wire       tx_busy;
    wire       line;                 // serial wire tx -> rx

    // RX side
    wire [7:0] rx_data;
    wire       rx_valid;

    uart_tx #(.CLK_FREQ(SIM_CLK), .BAUD(SIM_BAUD)) u_tx (
        .clk(clk), .rst(rst),
        .tx_data(tx_data), .tx_start(tx_start),
        .tx(line), .tx_busy(tx_busy)
    );

    uart_rx #(.CLK_FREQ(SIM_CLK), .BAUD(SIM_BAUD)) u_rx (
        .clk(clk), .rst(rst),
        .rx(line),
        .rx_data(rx_data), .rx_valid(rx_valid)
    );

    integer i, errors;
    reg [7:0] sent [0:N_BYTES-1];

    initial begin
        errors = 0;
        for (i = 0; i < N_BYTES; i = i + 1)
            sent[i] = (i * 37 + 13) & 8'hFF;   // arbitrary deterministic pattern

        repeat (4) @(posedge clk);
        rst = 0;
        repeat (4) @(posedge clk);

        for (i = 0; i < N_BYTES; i = i + 1) begin
            @(posedge clk);
            tx_data  <= sent[i];
            tx_start <= 1;
            @(posedge clk);
            tx_start <= 0;

            wait (rx_valid == 1);              // byte arrived
            @(posedge clk);
            if (rx_data !== sent[i]) begin
                errors = errors + 1;
                $display("  MISMATCH i=%0d  sent=%02h  got=%02h", i, sent[i], rx_data);
            end else begin
                $display("  ok       i=%0d  byte=%02h", i, rx_data);
            end

            wait (tx_busy == 0);              // let TX return to idle
            @(posedge clk);
        end

        if (errors == 0)
            $display("\nPASS: all %0d bytes round-tripped through the UART.", N_BYTES);
        else
            $display("\nFAIL: %0d / %0d byte mismatches.", errors, N_BYTES);
        $finish;
    end

    initial begin
        #50_000_000;
        $display("TIMEOUT");
        $finish;
    end
endmodule
