// swift-tools-version: 6.0
// Cohere Transcribe 2.0 Nano on Metal: hand-written GPU kernels, no ML framework. See README.md.
import PackageDescription

let package = Package(
    name: "cohere-metal",
    platforms: [.macOS("14.0"), .iOS("18.0")],
    products: [
        .library(name: "CohereMetal", targets: ["CohereMetal"]),
        .executable(name: "cohere-metal", targets: ["cohere-metal"]),
    ],
    targets: [
        .target(
            name: "CohereMetal",
            // The engine compiles the shader sources at run time for Metal 4. Xcode 26
            // compiles a .metal resource even with .copy, at this package's macOS 14
            // target, which has no tensor ops; it copies a folder resource as it is.
            resources: [.copy("Shaders")]
        ),
        .executableTarget(name: "cohere-metal", dependencies: ["CohereMetal"]),
        .testTarget(name: "CohereMetalTests", dependencies: ["CohereMetal"]),
    ],
    swiftLanguageModes: [.v5]
)
