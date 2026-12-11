package ee.gaile.whisper.service;

import ee.gaile.whisper.dto.TranscriptionResult;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.http.MediaType;
import org.springframework.http.client.ClientHttpResponse;
import org.springframework.stereotype.Service;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;
import org.springframework.web.multipart.MultipartFile;

import java.util.Locale;
import java.util.Map;
import java.util.Optional;

@Slf4j
@Service
@RequiredArgsConstructor
public class WhisperService {

    private final RestClient whisperClient;

    /**
     * @param speech also the intervals of speech, for the pause analysis
     * @param words  also the times of the words, to play a word from the recording
     * @param prompt the words the speech is expected to have (the number words of the numbers drill), null: none
     * @throws RestClientException when the Python service fails or is unavailable
     */
    public TranscriptionResult transcribe(MultipartFile file, String lang, boolean speech, boolean words,
                                          String prompt) {
        String filename = file.getOriginalFilename();
        String language = toWhisperLanguage(lang);
        boolean prompted = prompt != null && !prompt.isBlank();

        MultiValueMap<String, Object> parts = new LinkedMultiValueMap<>();
        parts.add("file", file.getResource());
        if (language != null) {
            parts.add("language", language);
        }
        if (speech) {
            parts.add("speech", "true");
        }
        if (words) {
            parts.add("words", "true");
        }
        if (prompted) {
            parts.add("prompt", prompt.strip());
        }

        log.info("Transcribing file: {} ({} bytes, language: {}{}{}{})", filename, file.getSize(),
                language != null ? language : "auto", speech ? ", speech intervals" : "", words ? ", words" : "",
                prompted ? ", with a prompt" : "");

        TranscriptionResult result;
        try {
            result = whisperClient.post()
                    .uri("/transcribe")
                    .contentType(MediaType.MULTIPART_FORM_DATA)
                    .body(parts)
                    .retrieve()
                    .body(TranscriptionResult.class);
        } catch (RestClientException e) {
            log.error("Transcription failed for {}: {}", filename, e.getMessage());
            throw e;
        }

        log.info("Transcribed {}: language {}, {} segments, {} chars",
                filename, result.language(), result.segments().size(), result.text().length());
        log.debug("Transcription of {}: {}", filename, result.text());
        return result;
    }

    /**
     * Sends a long recording to /transcribe-file of the Python service. The answer comes back open, whatever its
     * status: the caller passes it on and closes it.
     *
     * @param maxSeconds the longest audio to take
     * @param speakers   null: the voices are not told apart; "auto" or their number (2-8)
     * @throws RestClientException when the Python service is unavailable
     */
    public ClientHttpResponse transcribeFile(MultipartFile file, String lang, long maxSeconds, String speakers) {
        String language = toWhisperLanguage(lang);

        MultiValueMap<String, Object> parts = new LinkedMultiValueMap<>();
        parts.add("file", file.getResource());
        if (language != null) {
            parts.add("language", language);
        }
        parts.add("max_seconds", String.valueOf(maxSeconds));
        if (speakers != null) {
            parts.add("speakers", speakers);
        }

        log.info("Transcribing a long file: {} ({} bytes, language: {}, at most {} s, speakers: {})",
                file.getOriginalFilename(), file.getSize(), language != null ? language : "auto", maxSeconds,
                speakers != null ? speakers : "not told apart");
        return whisperClient.post()
                .uri("/transcribe-file")
                .contentType(MediaType.MULTIPART_FORM_DATA)
                .body(parts)
                .exchange((request, response) -> response, false);
    }

    /**
     * Starts loading the model if it is not loaded.
     *
     * @param language the BCP 47 tag of the speech to come (et-EE loads the Estonian model), null: the main model
     * @return {"loaded": true} when the model is already loaded
     */
    public Map<String, Object> warmup(String language) {
        String whisperLanguage = toWhisperLanguage(language);
        return whisperClient.post()
                .uri(uri -> uri.path("/warmup")
                        .queryParamIfPresent("language", Optional.ofNullable(whisperLanguage))
                        .build())
                .retrieve()
                .body(new ParameterizedTypeReference<>() {
                });
    }

    /**
     * Converts a BCP 47 tag (en-US, et-EE, ...) to the ISO 639-1 code Whisper expects (en, et, ...).
     * Returns null for auto-detection.
     */
    static String toWhisperLanguage(String lang) {
        if (lang == null || lang.isBlank() || "none".equalsIgnoreCase(lang)) {
            return null;
        }
        return lang.strip().split("[-_]")[0].toLowerCase(Locale.ROOT);
    }

}
