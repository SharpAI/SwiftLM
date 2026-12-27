import Foundation
import MLXInferenceCore
import XCTest
@testable import SwiftLM

final class MediaDataURITests: XCTestCase {
    private func messages(_ part: String) throws -> (
        SwiftLM.ChatCompletionRequest.Message, MLXInferenceCore.ChatCompletionRequest.Message
    ) {
        let data = Data(#"{"role":"user","content":[\#(part)]}"#.utf8)
        let decoder = JSONDecoder()
        return (
            try decoder.decode(SwiftLM.ChatCompletionRequest.Message.self, from: data),
            try decoder.decode(MLXInferenceCore.ChatCompletionRequest.Message.self, from: data)
        )
    }

    func testPercentEncodedImageDataURI() throws {
        // The 1x1 PNG from VLMExtractionTests.
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        let escaped = try XCTUnwrap(png.addingPercentEncoding(withAllowedCharacters: .alphanumerics))
        let bytes = try XCTUnwrap(Data(base64Encoded: png))
        let raw = bytes.map { String(format: "%%%02X", $0) }.joined()
        for input in [
            "data:image/png;base64,\(escaped)", "DaTa:image/png;base64,\(png)",
            "DATA:image/png;base64,\(escaped)", "DaTa:image/png,\(raw)",
            "DATA:image/png;base64,%20\(png)",
        ] {
            let (server, core) = try messages("""
                {"type":"image_url","image_url":{"url":"\(input)"}}
                """)
            for images in [server.toChatMessage().images, core.extractImages()] {
                guard case .ciImage(let image)? = images.first?.source else {
                    XCTFail("Expected a decoded PNG for \(input)")
                    continue
                }
                XCTAssertEqual(image.extent.width, 1)
                XCTAssertEqual(image.extent.height, 1)
            }
        }
    }

    func testCoreStillDropsUndecodableImageDataURIs() throws {
        for input in ["data:image/png;base64,AA==", "DaTa:image/png;base64,not-base64", "DATA:image/png;base64"] {
            let data = Data("""
                {"role":"user","content":[{"type":"image_url","image_url":{"url":"\(input)"}}]}
                """.utf8)
            let core = try JSONDecoder().decode(MLXInferenceCore.ChatCompletionRequest.Message.self, from: data)
            XCTAssertTrue(core.extractImages().isEmpty)
        }
    }

    func testImageReferencesStayURLs() throws {
        for input in ["https://example.com/DaTa:photo.png", "file:///tmp/DATA:photo.png"] {
            let (server, core) = try messages("""
                {"type":"image_url","image_url":{"url":"\(input)"}}
                """)
            for images in [server.toChatMessage().images, core.extractImages()] {
                guard case .url(let url)? = images.first?.source else {
                    XCTFail("Expected an image URL")
                    continue
                }
                XCTAssertEqual(url.absoluteString, input)
            }
        }
    }

    func testAudioKeepsItsBytesWithRawBase64AndDataURIs() throws {
        let wav = "UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAD7/w=="
        let expected = try XCTUnwrap(Data(base64Encoded: wav))
        let escaped = try XCTUnwrap(wav.addingPercentEncoding(withAllowedCharacters: .alphanumerics))
        for input in [
            wav, "data:audio/wav;base64,\(wav)", "data:audio/wav;base64,\(escaped)",
            "DaTa:audio/wav;base64,\(wav)", "DATA:audio/wav;base64,\(escaped)",
        ] {
            let (server, core) = try messages("""
                {"type":"input_audio","input_audio":{"data":"\(input)","format":"wav"}}
                """)
            XCTAssertEqual(core.extractAudio(), [expected])
            guard case .data(let bytes, let format)? = server.toChatMessage().audios.first?.source else {
                XCTFail("Expected WAV data")
                continue
            }
            XCTAssertEqual(bytes, expected)
            XCTAssertEqual(format, "wav")
        }
    }
}
