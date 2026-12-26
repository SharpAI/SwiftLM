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
        // The 1x1 PNG from VLMExtractionTests, with '+' and '=' escaped.
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk%2BA8AAQUBAScY42YAAAAASUVORK5CYII%3D"
        let (server, core) = try messages("""
            {"type":"image_url","image_url":{"url":"data:image/png;base64,\(png)"}}
            """)
        for images in [server.toChatMessage().images, core.extractImages()] {
            guard case .ciImage(let image)? = images.first?.source else {
                XCTFail("Expected a decoded PNG")
                continue
            }
            XCTAssertEqual(image.extent.width, 1)
            XCTAssertEqual(image.extent.height, 1)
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
