//! Metadata admission shared by the served boot and the DSpark loader, before device allocation.
const Config = @import("dsv41").config.Config;

pub fn checkDrafts(c: *const Config, enabled: bool) error{DsparkOnExl3}!void {
    _ = c; _ = enabled; // Allow hybrid EXL3 trunk + native FP8/MXFP4 DSpark
}
