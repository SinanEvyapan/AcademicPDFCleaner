"""Build the native double-clickable macOS application bundle: AcademicPDFCleaner.app."""

from __future__ import annotations

import os
import plistlib
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_BUNDLE = ROOT_DIR / "AcademicPDFCleaner.app"


def draw_master_icon(size: int = 1024) -> Image.Image:
    """Render a crisp macOS squircle icon depicting an academic book & scan-cleanup beam."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Outer macOS Big Sur / Sonoma / Tahoe squircle padding
    pad = int(size * 0.085)
    rad = int(size * 0.21)

    # Deep academic navy -> teal gradient background
    bg = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    bg_pixels = bg.load()
    for y in range(pad, size - pad):
        t = (y - pad) / max(1, (size - 2 * pad))
        r = int(24 * (1 - t) + 13 * t)
        g = int(68 * (1 - t) + 118 * t)
        b = int(142 * (1 - t) + 110 * t)
        for x in range(pad, size - pad):
            bg_pixels[x, y] = (r, g, b, 255)

    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([pad, pad, size - pad, size - pad], radius=rad, fill=255)
    img.paste(bg, (0, 0), mask)

    draw = ImageDraw.Draw(img)

    # Subtle inner border highlight
    draw.rounded_rectangle(
        [pad + 4, pad + 4, size - pad - 4, size - pad - 4],
        radius=rad - 4,
        outline=(255, 255, 255, 48),
        width=6,
    )

    # Crisp white restored page card
    px0, py0 = int(size * 0.25), int(size * 0.20)
    px1, py1 = int(size * 0.75), int(size * 0.80)
    # Soft drop shadow
    draw.rounded_rectangle([px0 + 10, py0 + 16, px1 + 10, py1 + 16], radius=36, fill=(8, 22, 44, 90))
    draw.rounded_rectangle([px0, py0, px1, py1], radius=34, fill=(250, 252, 255, 255))

    # Red/gold academic bookmark ribbon at top right of the page
    rx0 = int(size * 0.61)
    ry0 = py0
    rx1 = rx0 + int(size * 0.065)
    ry1 = py0 + int(size * 0.16)
    draw.polygon(
        [(rx0, ry0), (rx1, ry0), (rx1, ry1), ((rx0 + rx1) // 2, ry1 - 24), (rx0, ry1)],
        fill=(217, 119, 6, 255),
    )

    # Clean aligned academic typography lines on page
    lx0 = int(size * 0.32)
    lx1 = int(size * 0.68)
    line_y = int(size * 0.34)
    # Chapter heading bar
    draw.rounded_rectangle([lx0, line_y, int(size * 0.56), line_y + 26], radius=12, fill=(26, 68, 138, 255))
    line_y += 64

    for idx in range(5):
        end_x = lx1 if idx < 4 else int(size * 0.54)
        color = (45, 62, 86, 220) if idx < 2 else (13, 118, 108, 235)
        draw.rounded_rectangle([lx0, line_y, end_x, line_y + 18], radius=9, fill=color)
        line_y += 46

    # Glowing horizontal restoration scan beam across the middle of the page
    beam_y = int(size * 0.52)
    draw.rounded_rectangle(
        [int(size * 0.19), beam_y - 8, int(size * 0.81), beam_y + 8],
        radius=8,
        fill=(52, 211, 153, 245),
    )

    return img


def generate_icns(dest_icns: Path) -> None:
    """Generate AppIcon.icns using Pillow + macOS /usr/bin/iconutil."""
    master = draw_master_icon(1024)
    sizes = [
        ("icon_16x16.png", 16),
        ("icon_16x16@2x.png", 32),
        ("icon_32x32.png", 32),
        ("icon_32x32@2x.png", 64),
        ("icon_128x128.png", 128),
        ("icon_128x128@2x.png", 256),
        ("icon_256x256.png", 256),
        ("icon_256x256@2x.png", 512),
        ("icon_512x512.png", 512),
        ("icon_512x512@2x.png", 1024),
    ]

    with tempfile.TemporaryDirectory(prefix="apc_icon_") as tmp:
        iconset_dir = Path(tmp) / "AppIcon.iconset"
        iconset_dir.mkdir(parents=True, exist_ok=True)
        for fname, px in sizes:
            resized = master.resize((px, px), Image.Resampling.LANCZOS)
            resized.save(iconset_dir / fname, format="PNG")

        dest_icns.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["/usr/bin/iconutil", "-c", "icns", str(iconset_dir), "-o", str(dest_icns)],
            check=True,
        )


LAUNCHER_C = r'''
#include <CoreFoundation/CoreFoundation.h>
#include <errno.h>
#include <fcntl.h>
#include <libgen.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "project_dir.h"

static void show_error(const char *message) {
    fprintf(stderr, "AcademicPDFCleaner: %s\n", message);
    if (getenv("APC_NO_ALERTS")) return;
    CFStringRef text = CFStringCreateWithCString(NULL, message, kCFStringEncodingUTF8);
    if (!text) return;
    CFOptionFlags response = 0;
    CFUserNotificationDisplayAlert(0, kCFUserNotificationStopAlertLevel, NULL, NULL, NULL,
                                   CFSTR("AcademicPDFCleaner could not start"), text,
                                   CFSTR("OK"), NULL, NULL, &response);
    CFRelease(text);
}

/* 0 = usable project folder, otherwise the errno explaining why not */
static int check_root(const char *root) {
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/backend/desktop_main.py", root);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return errno;
    close(fd);
    snprintf(path, sizeof(path), "%s/.venv/bin/python", root);
    return access(path, X_OK) == 0 ? 0 : errno;
}

static void open_log(void) {
    const char *home = getenv("HOME");
    if (!home || isatty(STDERR_FILENO) || getenv("APC_SELF_TEST")) return;
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/Library/Logs/AcademicPDFCleaner.log", home);
    struct stat st;
    int flags = O_WRONLY | O_CREAT | O_APPEND;
    if (stat(path, &st) == 0 && st.st_size > 1000000) flags |= O_TRUNC;
    int fd = open(path, flags, 0644);
    if (fd < 0) return;
    dup2(fd, STDOUT_FILENO);
    dup2(fd, STDERR_FILENO);
    if (fd > STDERR_FILENO) close(fd);
}

int main(int argc, char *argv[]) {
    open_log();

    char exe_path[PATH_MAX], real_exe[PATH_MAX];
    uint32_t size = sizeof(exe_path);
    if (_NSGetExecutablePath(exe_path, &size) != 0 || realpath(exe_path, real_exe) == NULL) {
        show_error("Could not resolve the application path.");
        return 1;
    }

    /* <bundle>/Contents/MacOS/AcademicPDFCleaner */
    char bundle[PATH_MAX], parent[PATH_MAX], tmp[PATH_MAX];
    snprintf(tmp, sizeof(tmp), "%s", real_exe);
    for (int i = 0; i < 3; i++) {
        snprintf(bundle, sizeof(bundle), "%s", dirname(tmp));
        snprintf(tmp, sizeof(tmp), "%s", bundle);
    }
    snprintf(parent, sizeof(parent), "%s", dirname(tmp));

    const char *root = check_root(parent) == 0 ? parent : APC_PROJECT_DIR;
    int problem = check_root(root);
    if (problem != 0) {
        char msg[PATH_MAX + 512];
        if (problem == EPERM || problem == EACCES) {
            snprintf(msg, sizeof(msg),
                     "macOS blocked access to the project folder:\n%s\n\nAllow it in System Settings > "
                     "Privacy & Security > Files and Folders > AcademicPDFCleaner, then open the app again.", root);
        } else {
            snprintf(msg, sizeof(msg),
                     "The project folder or its Python environment was not found:\n%s\n\nIf you moved or "
                     "renamed the folder, run Install_Mac.command in it again.", root);
        }
        show_error(msg);
        return 1;
    }

    const char *old_path = getenv("PATH");
    char new_path[8192];
    snprintf(new_path, sizeof(new_path), "/opt/homebrew/bin:/usr/local/bin:%s",
             (old_path && *old_path) ? old_path : "/usr/bin:/bin:/usr/sbin:/sbin");
    setenv("PATH", new_path, 1);
    setenv("PYTHONPATH", root, 1);
    unsetenv("PYTHONHOME");
    setenv("APC_APP_BUNDLE", bundle, 1);

    if (chdir(root) != 0) {
        show_error("Could not open the project folder.");
        return 1;
    }

    char python_bin[PATH_MAX];
    snprintf(python_bin, sizeof(python_bin), "%s/.venv/bin/python", root);

    char **new_argv = calloc((size_t)argc + 4, sizeof(char *));
    if (!new_argv) return 1;
    new_argv[0] = python_bin;
    new_argv[1] = "-m";
    new_argv[2] = "backend.desktop_main";
    for (int i = 1; i < argc; i++) new_argv[i + 2] = argv[i];

    execv(python_bin, new_argv);
    show_error("Failed to start the Python environment (.venv/bin/python).");
    return 1;
}
'''


def build_app_bundle() -> Path:
    """Create AcademicPDFCleaner.app with Info.plist, AppIcon.icns, and native launcher."""
    if APP_BUNDLE.exists():
        shutil.rmtree(APP_BUNDLE)

    contents_dir = APP_BUNDLE / "Contents"
    macos_dir = contents_dir / "MacOS"
    resources_dir = contents_dir / "Resources"
    macos_dir.mkdir(parents=True, exist_ok=True)
    resources_dir.mkdir(parents=True, exist_ok=True)

    # 1. PkgInfo
    (contents_dir / "PkgInfo").write_text("APPL????", encoding="ascii")

    # 2. AppIcon.icns
    icns_path = resources_dir / "AppIcon.icns"
    generate_icns(icns_path)

    # 3. Info.plist (with PDF drag-and-drop registration)
    info_plist = {
        "CFBundleName": "AcademicPDFCleaner",
        "CFBundleDisplayName": "AcademicPDFCleaner",
        "CFBundleIdentifier": "com.academicpdfcleaner.desktop",
        "CFBundleVersion": "2.0.0",
        "CFBundleShortVersionString": "2.0.0",
        "CFBundlePackageType": "APPL",
        "CFBundleSignature": "????",
        "CFBundleExecutable": "AcademicPDFCleaner",
        "CFBundleIconFile": "AppIcon",
        "LSMinimumSystemVersion": "12.0",
        "NSHighResolutionCapable": True,
        "NSDesktopFolderUsageDescription": "AcademicPDFCleaner runs from its project folder and saves cleaned PDFs there.",
        "NSDocumentsFolderUsageDescription": "AcademicPDFCleaner reads the PDFs you choose to clean.",
        "NSDownloadsFolderUsageDescription": "AcademicPDFCleaner reads the PDFs you choose to clean.",
        "NSSupportsAutomaticGraphicsSwitching": True,
        "CFBundleDocumentTypes": [
            {
                "CFBundleTypeName": "PDF Document",
                "CFBundleTypeRole": "Viewer",
                "LSHandlerRank": "Alternate",
                "LSItemContentTypes": ["com.adobe.pdf"],
                "CFBundleTypeExtensions": ["pdf", "PDF"],
            }
        ],
    }
    with (contents_dir / "Info.plist").open("wb") as fp:
        plistlib.dump(info_plist, fp)

    # 4. Native Mach-O launcher. The project location is baked in at build time, so the bundle keeps
    # working after it is copied or moved anywhere (/Applications, Desktop, Dock). If the bundle still
    # sits inside a project folder, that folder wins, so a moved/renamed project keeps working too.
    exe_target = macos_dir / "AcademicPDFCleaner"
    clang_bin = shutil.which("clang")
    if not clang_bin:
        raise RuntimeError("clang is required to build the launcher (install the Xcode Command Line Tools).")
    with tempfile.TemporaryDirectory(prefix="apc_c_") as tmp_c:
        c_file = Path(tmp_c) / "launcher.c"
        c_file.write_text(LAUNCHER_C, encoding="utf-8")
        root_literal = "".join(f"\\{byte:03o}" for byte in str(ROOT_DIR).encode("utf-8"))
        (Path(tmp_c) / "project_dir.h").write_text(
            f'#define APC_PROJECT_DIR "{root_literal}"\n', encoding="ascii"
        )
        subprocess.run(
            [clang_bin, "-O2", "-Wall", "-Wextra", str(c_file), "-o", str(exe_target),
             "-framework", "CoreFoundation"],
            check=True,
        )

    exe_target.chmod(exe_target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # Strip extended attributes (quarantine, Finder info) and ad-hoc sign the bundle
    subprocess.run(["/usr/bin/xattr", "-cr", str(APP_BUNDLE)], check=True)
    subprocess.run(["/usr/bin/codesign", "--force", "--deep", "--sign", "-", str(APP_BUNDLE)], check=True)

    return APP_BUNDLE


def install_to_applications(bundle: Path) -> Path:
    """Copy the bundle to /Applications (or ~/Applications without admin rights), replacing only this app."""
    folder = Path("/Applications")
    if not os.access(folder, os.W_OK):
        folder = Path.home() / "Applications"
        folder.mkdir(exist_ok=True)
    target = folder / bundle.name
    if target.exists():
        with (target / "Contents" / "Info.plist").open("rb") as fp:
            if plistlib.load(fp).get("CFBundleIdentifier") != "com.academicpdfcleaner.desktop":
                raise RuntimeError(f"{target} belongs to a different application; not replacing it.")
        shutil.rmtree(target)
    subprocess.run(["/usr/bin/ditto", str(bundle), str(target)], check=True)
    return target


if __name__ == "__main__":
    bundle = build_app_bundle()
    print(f"Built native macOS application bundle: {bundle}")
    if "--install" in sys.argv[1:]:
        print(f"Installed: {install_to_applications(bundle)}")
