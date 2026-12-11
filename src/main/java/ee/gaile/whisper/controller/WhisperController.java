package ee.gaile.whisper.controller;

import ee.gaile.whisper.dto.TranscriptionResult;
import ee.gaile.whisper.service.WhisperService;
import jakarta.servlet.http.HttpServletResponse;
import lombok.RequiredArgsConstructor;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.http.client.ClientHttpResponse;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RequestPart;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestClientResponseException;
import org.springframework.web.multipart.MultipartFile;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.http.HttpTimeoutException;
import java.util.Map;

/**
 * @author Aleksei Gaile 6 Nov 2025
 */
@RestController
@RequiredArgsConstructor
public class WhisperController {

    private final WhisperService whisperService;

    /**
     * @param speech true: the result has the intervals of speech too, see {@link TranscriptionResult#speech()}
     * @param words  true: the result has the times of the words too, see {@link TranscriptionResult#words()}
     * @param prompt the words the speech is expected to have, given to the model as the text before it
     */
    @PostMapping(value = "/transcribe/{selectedLang}", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public TranscriptionResult whisperTranscribe(@PathVariable("selectedLang") String selectedLang,
                                                 @RequestPart("file") MultipartFile file,
                                                 @RequestParam(value = "speech", defaultValue = "false") boolean speech,
                                                 @RequestParam(value = "words", defaultValue = "false") boolean words,
                                                 @RequestParam(value = "prompt", required = false) String prompt) {
        return whisperService.transcribe(file, selectedLang, speech, words, prompt);
    }

    /**
     * A long recording uploaded as a file. The answer of the Python service is passed on as it comes: a refusal
     * with its status, or the stream of JSON lines with the progress and at the end the result.
     *
     * @param maxSeconds the longest audio the caller takes
     * @param speakers   absent: the voices are not told apart; "auto" or their number: the segments of the result
     *                   tell who speaks
     */
    @PostMapping(value = "/transcribe-file/{selectedLang}", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public void transcribeFile(@PathVariable("selectedLang") String selectedLang,
                               @RequestPart("file") MultipartFile file,
                               @RequestParam("maxSeconds") long maxSeconds,
                               @RequestParam(value = "speakers", required = false) String speakers,
                               HttpServletResponse servletResponse) throws IOException {
        // written on the request thread (a virtual one) straight to the response: an asynchronous
        // StreamingResponseBody reached the client only at the end
        try (ClientHttpResponse response = whisperService.transcribeFile(file, selectedLang, maxSeconds, speakers);
             InputStream in = response.getBody()) {
            servletResponse.setStatus(response.getStatusCode().value());
            MediaType type = response.getHeaders().getContentType();
            if (type != null) {
                servletResponse.setContentType(type.toString());
            }
            copyFlushing(in, servletResponse.getOutputStream());
        }
    }

    /**
     * Every piece is sent on at once: a line of progress must not wait in a buffer. When the client goes away the
     * write fails, and closing the answer of the Python service stops the transcription there.
     */
    static void copyFlushing(InputStream in, OutputStream out) throws IOException {
        byte[] buffer = new byte[8192];
        int read;
        while ((read = in.read(buffer)) != -1) {
            out.write(buffer, 0, read);
            out.flush();
        }
    }

    /**
     * Loads the model ahead of a recording; answers at once.
     *
     * @param language the language of the speech to come, e.g. et-EE: Estonian has a model of its own
     */
    @PostMapping("/warmup")
    public Map<String, Object> warmup(@RequestParam(value = "language", required = false) String language) {
        return whisperService.warmup(language);
    }

    /**
     * Passes the whisper service error (status and {"error": ...} body) through to the client.
     */
    @ExceptionHandler(RestClientResponseException.class)
    public ResponseEntity<String> handleWhisperError(RestClientResponseException e) {
        return ResponseEntity.status(e.getStatusCode())
                .headers(headers -> headers.setContentType(e.getResponseHeaders().getContentType()))
                .body(e.getResponseBodyAsString());
    }

    @ExceptionHandler(ResourceAccessException.class)
    public ResponseEntity<Map<String, String>> handleWhisperUnavailable(ResourceAccessException e) {
        if (e.getCause() instanceof HttpTimeoutException) {
            return ResponseEntity.status(HttpStatus.GATEWAY_TIMEOUT)
                    .body(Map.of("error", "Whisper service timed out"));
        }
        return ResponseEntity.status(HttpStatus.BAD_GATEWAY)
                .body(Map.of("error", "Whisper service is unavailable"));
    }

}
