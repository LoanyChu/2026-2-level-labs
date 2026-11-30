"""
Generation by NGrams starter
"""

# pylint:disable=too-many-locals, unused-import, unused-variable, protected-access

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# pylint: disable=wrong-import-position
from lab_3_generate_by_ngrams.main import (
    BackOffGenerator,
    BeamSearchTextGenerator,
    GreedyTextGenerator,
    NGramLanguageModel,
    NGramLanguageModelReader,
    TextProcessor,
    WordProcessor,
)

def main() -> None:
    """
    Launches an implementation.

    In any case returns, None is returned
    """
    with open(
        "./lab_3_generate_by_ngrams/assets/Harry_Potter.txt", "r", encoding="utf-8"
    ) as text_file:
        text = text_file.read()

    print('Mark 4 task')

    text_processor = TextProcessor('_')
    encoded_text = text_processor.encode(text)
    if encoded_text is None:
        return

    decoded_text = text_processor.decode(encoded_text)
    if decoded_text is None:
        return

    print(
        f'Encoded text:\n{encoded_text[-100:]}\n\n'
        f'Decoded text:\n{decoded_text[-100:]}'
    )

    print('\nNGram LM check task')

    model = NGramLanguageModel(encoded_text, 7)
    print('Model built:', model.build())

    print('\nMark 6 task')

    greedy_generator = GreedyTextGenerator(model, text_processor)
    generated_text = greedy_generator.run('Vernon', 51)
    print('Generated text:')
    print(generated_text)

    print('\nMark 8 task')
    generator = BeamSearchTextGenerator(
        language_model=model,
        text_processor=text_processor,
        beam_width=3,
    )
    generated = generator.run('Vernon', 56)
    print('Generated text:')
    print(generated)

    print('\nMark 10 task 1')
    reader = NGramLanguageModelReader(
        "./lab_3_generate_by_ngrams/assets/en_own.json", '_'
    )
    models = []
    for ngram_size in (2, 3, 4):
        loaded_model = reader.load(ngram_size)
        if loaded_model is not None:
            models.append(loaded_model)

    backoff_generator = BackOffGenerator(tuple(language_models), reader.get_text_processor())
    generated_text = backoff_generator.run("Vernon", 100)
    assert generated_text, "BackOff generation failed"

    result = generated_text
    assert result

    print("\n===BACKOFF (100 symbols, Vernon)===")
    print(f"Generated text:\n{result}")

    #word_processor = WordProcessor("<eos>")
    #word_encoded = word_processor.encode(text)
    #assert word_encoded, "Word encoding failed"

    #word_models = []
    #for size in (2, 3, 4):
        #word_model = NGramLanguageModel(word_encoded, size)
        #assert word_model.build(), f"Building word-level model of size {size} failed"
        #word_models.append(word_model)

    #prompt = "Harry looked at"

    #greedy_word_result = GreedyTextGenerator(word_models[2], word_processor).run(prompt, 12)
    #assert greedy_word_result, "Word-level greedy generation failed"

    #beam_word_result = BeamSearchTextGenerator(word_models[2], word_processor, 3).run(prompt, 12)
    #assert beam_word_result, "Word-level beam search generation failed"

    #word_backoff = BackOffGenerator(tuple(word_models), word_processor)
    #backoff_word_result = word_backoff.run(prompt, 12)
    #assert backoff_word_result, "Word-level backoff generation failed"

    #greedy_letter_result = GreedyTextGenerator(greedy_model, text_processor).run(prompt, 60)
    #assert greedy_letter_result, "Letter-level greedy generation failed"

    #beam_letter_result = BeamSearchTextGenerator(greedy_model, text_processor, 3).run(prompt, 60)
    #assert beam_letter_result, "Letter-level beam search generation failed"

    #backoff_letter_result = backoff_generator.run(prompt, 60)
    #assert backoff_letter_result, "Letter-level backoff generation failed"

    #print("\n===COMPARISON WORD V/S LETTER (Harry looked at)===")
    #print(f"\n GREEDY (words):\n{greedy_word_result}")
    #print(f"\n GREEDY (letters):\n{greedy_letter_result}")
    #print(f"\n BEAMSEARCH (words):\n{beam_word_result}")
    #print(f"\n BEAMSEARCH (letters):\n{beam_letter_result}")
    #print(f"\n BACKOFF (words):\n{backoff_word_result}")
    #print(f"\n BACKOFF (letters):\n{backoff_letter_result}")

if __name__ == "__main__":
    main()
