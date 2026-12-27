// The words on a picture of the screen, with Apple's own text recognition. For the trial first_open.py.
import Foundation
import Vision

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
try VNImageRequestHandler(url: URL(fileURLWithPath: CommandLine.arguments[1]), options: [:]).perform([request])
for seen in request.results ?? [] {
    if let best = seen.topCandidates(1).first { print(best.string) }
}
