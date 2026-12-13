set shell := ["bash", "-euo", "pipefail", "-c"]

bundle_id := "ai.tamber.stableaudio3"

# Jamie's free Personal Team. eacp's AppleSetup.cmake forces its own team into
# the cache for iOS, so the team goes on the xcodebuild line, which wins.
team := "DN5WMFL5W5"

# Build the desktop targets (Release). EACP=$HOME/eacp builds against a local eacp.
build: configure
    cmake --build build

[private]
configure:
    [[ -f build/CMakeCache.txt ]] || cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DEACP_UNITY_BUILD=OFF ${EACP:+-DCPM_eacp_SOURCE=$EACP}

# Build and run a desktop app under Apps/ (e.g. just run Sa3Cli --prompt "lofi", just run Sa3Http --port 8080).
[positional-arguments]
run app *args: configure
    #!/usr/bin/env bash
    set -euo pipefail
    requested="$1"
    shift
    normalized="$(printf '%s' "$requested" | tr '[:upper:]' '[:lower:]' | tr -d '_-')"
    case "$normalized" in
        cli)   normalized="sa3cli" ;;
        http)  normalized="sa3http" ;;
        codec) normalized="sa3codec" ;;
        sa3ios|ios)
            echo "Sa3iOS is an iOS app; run 'just ios-sim' or 'just ios'." >&2
            exit 1
            ;;
    esac
    target=""
    apps=()
    for dir in Apps/*/; do
        name="$(basename "$dir")"
        [[ "$name" == "Sa3iOS" ]] && continue
        apps+=("$name")
        candidate="$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]' | tr -d '_-')"
        if [[ "$candidate" == "$normalized" ]]; then
            target="$name"
        fi
    done
    if [[ -z "$target" ]]; then
        echo "Unknown app '$requested'. Available apps: ${apps[*]}" >&2
        exit 1
    fi
    cmake --build build --target "$target"
    exec "build/Apps/$target/$target" "$@"

# Build and generate audio (forwards flags such as --prompt, --batch, --seed, --output-dir).
[positional-arguments]
create *args: configure
    cmake --build build --target Sa3Cli
    exec build/Apps/Sa3Cli/Sa3Cli "$@"

# Build and run the batching HTTP server (forwards flags such as --port, --model, --max-batch-size).
[positional-arguments]
serve *args: configure
    cmake --build build --target Sa3Http
    exec build/Apps/Sa3Http/Sa3Http "$@"

# Encode a WAV to SAME-L latents as JSON, or decode them back (Sa3Codec).
codec command input output: configure
    cmake --build build --target Sa3Codec
    exec build/Apps/Sa3Codec/Sa3Codec {{command}} "{{input}}" -o "{{output}}"

# Build and run on a simulator (by name).
ios-sim sim="iPhone 17 Pro":
    [[ -f build-ios-sim/CMakeCache.txt ]] || cmake -G Xcode -B build-ios-sim -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphonesimulator -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED=NO -DEACP_UNITY_BUILD=OFF ${EACP:+-DCPM_eacp_SOURCE=$EACP}
    cmake --build build-ios-sim --config Release --target StableAudio3iOS -- -sdk iphonesimulator
    xcrun simctl boot "{{sim}}" 2>/dev/null || true
    open -a Simulator
    xcrun simctl install "{{sim}}" build-ios-sim/Apps/Sa3iOS/Release-iphonesimulator/StableAudio3iOS.app
    xcrun simctl terminate "{{sim}}" {{bundle_id}} 2>/dev/null || true
    xcrun simctl launch --console-pty "{{sim}}" {{bundle_id}}

# Build, sign, install and run on a phone (devicectl name or UDID).
ios device="pond":
    [[ -f build-ios/CMakeCache.txt ]] || cmake -G Xcode -B build-ios -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_XCODE_ATTRIBUTE_CODE_SIGN_STYLE=Automatic -DEACP_UNITY_BUILD=OFF ${EACP:+-DCPM_eacp_SOURCE=$EACP}
    cmake --build build-ios --config Release --target StableAudio3iOS -- -sdk iphoneos -allowProvisioningUpdates -allowProvisioningDeviceRegistration DEVELOPMENT_TEAM={{team}} CODE_SIGN_IDENTITY="Apple Development"
    xcrun devicectl device install app --device "{{device}}" build-ios/Apps/Sa3iOS/Release-iphoneos/StableAudio3iOS.app
    xcrun devicectl device process launch --terminate-existing --console --device "{{device}}" {{bundle_id}}

# List phones devicectl can see.
devices:
    xcrun devicectl list devices

# Build and run the SA3 tests.
test: build
    env -u EACP_ROOT_LOOP ctest --test-dir build -R '^SA3' --output-on-failure
