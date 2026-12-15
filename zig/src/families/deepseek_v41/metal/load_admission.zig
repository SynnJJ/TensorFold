//! Check the draft projection format before loading the large EXL3 trunk.
const host = @import("dsv41");
const std = @import("std");

pub fn checkDrafts(c: *const host.config.Config, enabled: bool, pack: *const host.pack.Pack) error{DsparkOnExl3}!void {
    if (!enabled or c.format != .exl3 or c.mtp_layers == 0) return;
    for (0..c.mtp_layers) |i| {
        var buf: [80]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, "mtp.{d}.attn.wq_a", .{i}) catch unreachable;
        const p = host.projection.releaseOf(pack, key) catch return error.DsparkOnExl3;
        if (p != .fp8_block or p.fp8_block.k != c.hidden or p.fp8_block.n != c.q_lora) return error.DsparkOnExl3;
    }
}
