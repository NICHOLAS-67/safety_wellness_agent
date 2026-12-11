import re
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_anonymizer import AnonymizerEngine


analyzer = AnalyzerEngine()
anonymizer = AnonymizerEngine()

# Add custom recognizer for Singapore NRIC/FIN (e.g., S1234567A)
nric_pattern = Pattern(name="sg_nric", regex=r"\b[STFGM]\d{7}[A-Z]\b", score=0.9)
nric_recognizer = PatternRecognizer(supported_entity="SG_NRIC", patterns=[nric_pattern])
analyzer.registry.add_recognizer(nric_recognizer)

# Add custom recognizer for Singapore Phone Numbers (+65 or 8 digits starting with 6/8/9)
sg_phone_pattern = Pattern(name="sg_phone", regex=r"\b(?:\+65\s?)?[689]\d{3}\s?\d{4}\b", score=0.85)
sg_phone_recognizer = PatternRecognizer(supported_entity="SG_PHONE", patterns=[sg_phone_pattern])
analyzer.registry.add_recognizer(sg_phone_recognizer)


def scrub_pii(text: str) -> str:
    """Detects and masks PII locally before sending text to cloud APIs."""
    results = analyzer.analyze(
        text=text,
        entities=["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "LOCATION", "SG_NRIC", "SG_PHONE"],
        language="en"
    )
    anonymized_result = anonymizer.anonymize(text=text, analyzer_results=results)
    return anonymized_result.text

# Example usage
if __name__ == "__main__":
    sample_text = "My name is John Tan, my NRIC is S1234567A, and my phone number is +65 9123 4567. I live in Tampines."
    sample_text2 = "Contact me at 91234567 or email me at winstonyeo@gmail.com. My NRIC is T7654321B and I live in Jurong."
    
    scrubbed_text = scrub_pii(sample_text)
    scrubbed_text2 = scrub_pii(sample_text2)
    
    print("Original Text:", sample_text)
    print("Scrubbed Text:", scrubbed_text)

    print("\nOriginal Text 2:", sample_text2)
    print("Scrubbed Text 2:", scrubbed_text2)