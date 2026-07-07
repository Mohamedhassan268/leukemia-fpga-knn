// ============================================================================
// knn_classifier.v - KNN-1 Manhattan Distance Classifier
//
// 4-class leukemia classification (Benign, Early Pre-B, Pre-B, Pro-B)
// 100 prototypes (25 per class) × 64 features × 16-bit signed
// Manhattan distance, argmin → predicted class (0-3)
//
// Latency: ~6,500 cycles @ 100 MHz = 65 μs
// BRAM:    100 × 64 × 16-bit = 100 Kbit (5% of Virtex-5 LX50T)
// ============================================================================

module knn_classifier #(
    parameter N_PROTO         = 100,
    parameter N_FEAT          = 64,
    parameter DATA_WIDTH      = 16,
    parameter N_CLASSES        = 4,
    parameter PROTO_PER_CLASS = 25
)(
    input  wire                         clk,
    input  wire                         rst,

    // Feature write port (from UART receiver)
    input  wire                         feat_wr_en,
    input  wire [5:0]                   feat_wr_addr,   // 0..63
    input  wire signed [DATA_WIDTH-1:0] feat_wr_data,

    // Control
    input  wire                         start,
    output reg                          done,
    output reg  [1:0]                   pred_class      // 0-3
);

    // =========================================================================
    // Prototype ROM - 100 × 64 = 6,400 entries
    // Layout: proto[0] feat[0..63], proto[1] feat[0..63], ...
    // Initialized from proto_rom.hex via $readmemh
    // =========================================================================
    localparam ROM_DEPTH  = N_PROTO * N_FEAT;       // 6400
    localparam ROM_ADDR_W = 13;                     // ceil(log2(6400))

    (* ram_style = "block" *) reg signed [DATA_WIDTH-1:0] proto_rom [0:ROM_DEPTH-1];

    initial begin
        $readmemh("proto_rom.hex", proto_rom);
    end

    // =========================================================================
    // Input feature RAM - 64 × 16-bit, written by UART, read during classify
    // =========================================================================
    (* ram_style = "block" *) reg signed [DATA_WIDTH-1:0] feat_ram [0:N_FEAT-1];

    always @(posedge clk) begin
        if (feat_wr_en)
            feat_ram[feat_wr_addr] <= feat_wr_data;
    end

    // =========================================================================
    // State machine registers (declared early for use in label logic)
    // =========================================================================
    localparam S_IDLE    = 3'd0;
    localparam S_INIT    = 3'd1;
    localparam S_ADDR    = 3'd2;
    localparam S_CALC    = 3'd3;
    localparam S_COMPARE = 3'd4;
    localparam S_DONE    = 3'd5;

    reg [2:0]  state;
    reg [6:0]  proto_idx;                          // 0..99
    reg [6:0]  feat_idx;                           // 0..63

    // =========================================================================
    // Prototype label from index (25 per class, ordered)
    //   0-24  → class 0 (Benign)
    //   25-49 → class 1 (Early Pre-B)
    //   50-74 → class 2 (Pre-B)
    //   75-99 → class 3 (Pro-B)
    // =========================================================================
    reg [1:0] current_label;
    always @(*) begin
        if (proto_idx < 25)
            current_label = 2'd0;
        else if (proto_idx < 50)
            current_label = 2'd1;
        else if (proto_idx < 75)
            current_label = 2'd2;
        else
            current_label = 2'd3;
    end
    reg [31:0] distance;
    reg [31:0] min_distance;
    reg [1:0]  best_class;

    // Pipeline registers for ROM/RAM read (1-cycle latency)
    reg signed [DATA_WIDTH-1:0] proto_val;
    reg signed [DATA_WIDTH-1:0] feat_val;

    // Read addresses
    reg [ROM_ADDR_W-1:0] rom_addr;
    reg [5:0]            ram_addr;

    // Registered reads from ROM and RAM
    always @(posedge clk) begin
        proto_val <= proto_rom[rom_addr];
        feat_val  <= feat_ram[ram_addr];
    end

    // =========================================================================
    // Manhattan distance: |feat - proto| (combinational)
    // =========================================================================
    wire signed [DATA_WIDTH:0] diff = feat_val - proto_val;  // 17-bit signed
    wire [DATA_WIDTH:0] abs_diff = diff[DATA_WIDTH] ? (~diff + 1) : diff;

    // =========================================================================
    // Main FSM
    // =========================================================================
    // Multiply helper: proto_idx × 64
    // 64 = 2^6, so multiply is just a left shift
    wire [ROM_ADDR_W-1:0] proto_base = {proto_idx, 6'b0};  // proto_idx << 6

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state        <= S_IDLE;
            proto_idx    <= 0;
            feat_idx     <= 0;
            distance     <= 0;
            min_distance <= 32'hFFFFFFFF;
            best_class   <= 0;
            pred_class   <= 0;
            done         <= 0;
            rom_addr     <= 0;
            ram_addr     <= 0;
        end else begin
            done <= 0;

            case (state)
                S_IDLE: begin
                    if (start) begin
                        proto_idx    <= 0;
                        min_distance <= 32'hFFFFFFFF;
                        best_class   <= 0;
                        state        <= S_INIT;
                    end
                end

                S_INIT: begin
                    feat_idx <= 0;
                    distance <= 0;
                    // Issue first read
                    rom_addr <= proto_base;       // proto_idx * 64 + 0
                    ram_addr <= 0;
                    state    <= S_ADDR;
                end

                // Pipeline fill: wait 1 cycle for ROM/RAM data
                S_ADDR: begin
                    rom_addr <= proto_base + 1;
                    ram_addr <= 1;
                    feat_idx <= 1;
                    state    <= S_CALC;
                end

                S_CALC: begin
                    // Accumulate |diff| from previous read
                    distance <= distance + {15'd0, abs_diff};

                    if (feat_idx < N_FEAT) begin
                        rom_addr <= proto_base + feat_idx + 1;
                        ram_addr <= feat_idx + 1;
                        feat_idx <= feat_idx + 1;
                    end else begin
                        state <= S_COMPARE;
                    end
                end

                S_COMPARE: begin
                    if (distance < min_distance) begin
                        min_distance <= distance;
                        best_class   <= current_label;
                    end

                    if (proto_idx < N_PROTO - 1) begin
                        proto_idx <= proto_idx + 1;
                        state     <= S_INIT;
                    end else begin
                        pred_class <= best_class;
                        state      <= S_DONE;
                    end
                end

                S_DONE: begin
                    done  <= 1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
