package ee.gaile.whisper.dto;

import com.fasterxml.jackson.annotation.JsonInclude;

import java.util.List;

/**
 * @param speech the intervals of speech (the gaps between them are the pauses); only when they were asked for
 * @param words  the words with their times; only when they were asked for
 */
public record TranscriptionResult(String text, String language, List<Segment> segments,
                                  @JsonInclude(JsonInclude.Include.NON_NULL) List<Interval> speech,
                                  @JsonInclude(JsonInclude.Include.NON_NULL) List<Word> words) {

    public record Segment(double start, double end, String text) {
    }

    /**
     * A word as the model heard it, with the seconds it takes in the audio
     */
    public record Word(double start, double end, String word) {
    }

    /**
     * Seconds from the start of the audio.
     */
    public record Interval(double start, double end) {
    }

}
