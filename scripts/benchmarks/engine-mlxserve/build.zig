const std = @import("std");

pub fn build(b: *std.Build) void {
    _ = @import("build/plugins.zig").generate(b, false);
    const target = b.standardTargetOptions(.{
        .default_target = .{ .os_version_min = .{ .semver = .{ .major = 26, .minor = 2, .patch = 0 } } },
    });
    const optimize = b.standardOptimizeOption(.{});
    const ios = target.result.os.tag == .ios;
    const mlx_dir = b.pathResolve(&.{
        b.root.root_dir.path orelse ".",
        b.option([]const u8, "mlx-dir", "MLX install prefix") orelse "lib/mlx",
    });
    const mlxc_dir = b.pathResolve(&.{
        b.root.root_dir.path orelse ".",
        b.option([]const u8, "mlxc-dir", "mlx-c install prefix") orelse mlx_dir,
    });
    const sdk = std.mem.trim(u8, b.run(&.{ "xcrun", "--sdk", if (ios) "iphoneos" else "macosx", "--show-sdk-path" }), " \r\n");
    const common_dir = b.option([]const u8, "common-dir", "Shared benchmark sources") orelse "../../../common-cpp/src";
    const options = b.addOptions();
    const release_tag = b.option([]const u8, "release-tag", "MLX-Serve release tag") orelse
        std.mem.trim(u8, b.run(&.{ "git", "describe", "--tags", "--exact-match", "HEAD" }), " \r\n");
    options.addOption([]const u8, "version", std.mem.trimStart(u8, release_tag, "v"));
    options.addOption([]const u8, "git_sha", "");
    options.addOption([]const u8, "mlx_c_version", "source");
    options.addOption([]const u8, "ds4_commit", "disabled");
    options.addOption([]const u8, "llama_tag", "disabled");
    options.addOption(bool, "ds4_engine", false);
    options.addOption(bool, "llama_engine", false);
    options.addOption(bool, "units", false);
    options.addOption(bool, "ios", ios);
    options.addOption(bool, "mas", ios);
    options.addOption(bool, "slow_tests", false);

    const mod = b.createModule(.{
        .root_source_file = b.path(if (ios) "src/bench_ios.zig" else "src/bench_main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .link_libcpp = true,
    });
    mod.addOptions("build_options", options);
    mod.addImport("mlx_stamp", @import("build/config.zig").mlxStampModule(b, "lib/mlx/.version"));
    const libs = @import("build/libs.zig");
    libs.addVendoredSources(b, mod);
    const c_modules = libs.CModules.init(b, target, optimize);
    mod.addImport("stb", c_modules.stb);
    mod.addImport("webp", c_modules.webp);
    mod.addImport("jinja_c", c_modules.jinja_c);
    _ = libs.addExl3Module(b, mod, target, optimize);
    const embedded = libs.Embedded.init(b, target, optimize);
    mod.addImport("mlx_steel_sources", embedded.mlx_steel_sources);
    mod.addIncludePath(b.path("lib/jinja_cpp"));

    // Compile the vendored Jinja sources instead of using its checked-in archive.
    inline for (.{ "jinja_wrapper", "caps", "lexer", "parser", "runtime", "jinja_string", "value" }) |name| {
        mod.addCSourceFile(.{
            .file = b.path("lib/jinja_cpp/" ++ name ++ ".cpp"),
            .flags = &.{ "-std=c++17", "-O2", "-DNDEBUG" },
        });
    }
    libs.addAneSources(b, mod);

    const system = b.addTranslateC(.{
        .root_source_file = b.path("src/bench_system.h"),
        .target = target,
        .optimize = optimize,
    });
    const include: std.Build.LazyPath = .{ .cwd_relative = b.fmt("{s}/usr/include", .{sdk}) };
    system.addSystemIncludePath(include);
    system.addIncludePath(.{ .cwd_relative = b.pathResolve(&.{common_dir}) });
    mod.addSystemIncludePath(include);
    mod.addLibraryPath(.{ .cwd_relative = b.fmt("{s}/usr/lib", .{sdk}) });
    if (ios) {
        const surface = b.addWriteFiles();
        _ = surface.add("IOSurface/IOSurface.h", "#include <IOSurface/IOSurfaceRef.h>\n");
        mod.addIncludePath(surface.getDirectory());
    }
    mod.addImport("system_c", system.createModule());
    mod.addCSourceFile(.{
        .file = .{ .cwd_relative = b.pathResolve(&.{ common_dir, "memory_counters.c" }) },
        .flags = &.{"-O2"},
    });
    mod.addCSourceFile(.{
        .file = .{ .cwd_relative = b.pathResolve(&.{ common_dir, "apple_temp_sensors.c" }) },
        .flags = &.{"-O2"},
    });
    mod.addCSourceFile(.{
        .file = .{ .cwd_relative = b.pathResolve(&.{ common_dir, "energy_counters.c" }) },
        .flags = &.{"-O2"},
    });
    mod.addIncludePath(.{ .cwd_relative = b.pathResolve(&.{common_dir}) });
    mod.addIncludePath(.{ .cwd_relative = b.pathJoin(&.{ mlx_dir, "include" }) });
    mod.addIncludePath(.{ .cwd_relative = b.pathJoin(&.{ mlxc_dir, "include" }) });
    mod.addSystemFrameworkPath(.{ .cwd_relative = b.fmt("{s}/System/Library/Frameworks", .{sdk}) });
    if (ios) {
        const lib = b.addLibrary(.{ .name = "engine-mlxserve", .root_module = mod, .linkage = .static });
        lib.bundle_compiler_rt = true;
        b.installArtifact(lib);
    } else {
        libs.addStreamSources(b, mod, false);
        mod.addIncludePath(.{ .cwd_relative = b.pathJoin(&.{ mlx_dir, "include/metal_cpp" }) });

        mod.linkSystemLibrary("webp", .{ .use_pkg_config = .force });
        mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ mlxc_dir, "lib" }) });
        mod.addRPath(.{ .cwd_relative = b.pathJoin(&.{ mlxc_dir, "lib" }) });
        mod.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ mlx_dir, "lib" }) });
        mod.addRPath(.{ .cwd_relative = b.pathJoin(&.{ mlx_dir, "lib" }) });
        mod.linkSystemLibrary("mlxc", .{ .use_pkg_config = .no });
        mod.linkSystemLibrary("IOReport", .{ .use_pkg_config = .no });
        inline for (.{ "IOKit", "CoreFoundation", "Foundation", "Metal", "IOSurface", "Accelerate" }) |name| {
            mod.linkFramework(name, .{});
        }
        const exe = b.addExecutable(.{ .name = "engine-mlxserve", .root_module = mod });
        b.installArtifact(exe);
    }

    const unit_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_request.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const test_step = b.step("test", "Test benchmark request validation and metrics");
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);
}
