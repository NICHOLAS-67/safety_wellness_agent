import re
import streamlit as st
from openai import OpenAI
from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
from presidio_anonymizer import AnonymizerEngine

st.title("SEA-Guard & Presidio Local Tester")
st.caption("Targeted Singapore PII Redaction + AI Singapore's SEA-Guard API")


@st.cache_resource
def load_presidio():
    analyzer = AnalyzerEngine()

    # 1. Singapore NRIC / FIN (S, T, F, G, M + 7 digits + checksum letter)
    nric_pattern = Pattern(
        name="sg_nric_pattern",
        regex=r"(?i)\b[STFGM]\d{7}[A-Z]\b",
        score=0.85,
    )
    analyzer.registry.add_recognizer(
        PatternRecognizer(supported_entity="SG_NRIC", patterns=[nric_pattern])
    )

    # 2. Singapore Vehicle Registration Plate (e.g., SBA1234A, EA123B)
    car_pattern = Pattern(
        name="sg_car_plate_pattern",
        regex=r"(?i)\b[A-Z]{1,3}\d{1,4}[A-Z]\b",
        score=0.75,
    )
    analyzer.registry.add_recognizer(
        PatternRecognizer(supported_entity="CAR_REGISTRATION", patterns=[car_pattern])
    )

    # 3. Singapore 6-Digit Postal Code (with optional 'S(' or 'Singapore' context, or standalone 6 digits)
    postal_pattern = Pattern(
        name="sg_postal_pattern",
        regex=r"\b\d{6}\b",
        score=0.65,
    )
    analyzer.registry.add_recognizer(
        PatternRecognizer(supported_entity="POSTAL_CODE", patterns=[postal_pattern])
    )

    # 4. Singapore Phone Number (8 digits starting with 6, 8, or 9, with optional +65)
    sg_phone_pattern = Pattern(
        name="sg_phone_pattern",
        regex=r"\b(?:\+65\s?)?[689]\d{3}\s?\d{4}\b",
        score=0.80,
    )
    analyzer.registry.add_recognizer(
        PatternRecognizer(supported_entity="SG_PHONE_NUMBER", patterns=[sg_phone_pattern])
    )

    anonymizer = AnonymizerEngine()
    return analyzer, anonymizer


analyzer, anonymizer = load_presidio()

# Restrict Presidio strictly to these entities so names, dates, and general numbers are NOT over-redacted
TARGET_ENTITIES = [
    "SG_NRIC",
    "CAR_REGISTRATION",
    "POSTAL_CODE",
    "SG_PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "CREDIT_CARD",
]

HIGH_RISK_ENTITIES = {"SG_NRIC", "CREDIT_CARD"}


def scrub_and_classify_pii(text: str):
    if not text.strip():
        return text, [], []

    results = analyzer.analyze(
        text=text,
        language="en",
        entities=TARGET_ENTITIES,
        score_threshold=0.6,  # Higher threshold avoids false positives on casual text
    )

    # Extract exclusive classified entity labels for downstream safety reinforcement
    classified_types = sorted({res.entity_type for res in results}) # this will give us a list of unique entity types detected in the text

    anonymized_result = anonymizer.anonymize(text=text, analyzer_results=results)
    return anonymized_result.text, results, classified_types


# --- Sidebar Controls ---
api_key = st.sidebar.text_input(
    "SEA-LION API Key", type="password", placeholder="Paste your free key here..."
)
enable_presidio = st.sidebar.checkbox("Enable Targeted Presidio PII Redaction", value=True)

# --- Main Input UI ---
user_prompt = st.text_area(
    "User Prompt",
    placeholder="Enter text in English, Singlish, Malay, Chinese, Tamil, etc...",
)
assistant_reply = st.text_area(
    "Assistant Response (Optional)",
    placeholder="Leave blank to check the user prompt only...",
)

SINGLISH_PROFANITIES = ["knn", "kanina", "cb", "chibai", "pundek", "babi", "nb", "anjing"]
PROFANITY_REGEX = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in SINGLISH_PROFANITIES) + r")\b",
    re.IGNORECASE,
)

if st.button("Check Safety", type="primary"):
    if not api_key:
        st.error("Please paste your free SEA-LION API key in the sidebar first.")
    elif not user_prompt.strip() and not assistant_reply.strip():
        st.warning("Please enter a prompt or response to check.")
    elif PROFANITY_REGEX.search(user_prompt):
        st.warning("Blocked locally: User prompt contains Singlish profanity.")
    else:
        clean_prompt = user_prompt
        clean_reply = assistant_reply
        detected_entities = []
        classified_types = []

        # Step 1: Targeted local PII scrubbing & classification
        if enable_presidio:
            clean_prompt, prompt_entities, prompt_types = scrub_and_classify_pii(user_prompt)
            clean_reply, reply_entities, reply_types = scrub_and_classify_pii(assistant_reply)

            detected_entities = prompt_entities + reply_entities
            classified_types = sorted(set(prompt_types + reply_types))

            if detected_entities:
                st.info(
                    f"Presidio redacted {len(detected_entities)} exclusive PII item(s): "
                    f"**{', '.join(classified_types)}**"
                )

                # Reinforce safety check if high-sensitivity IDs/financials were present
                if any(ent in HIGH_RISK_ENTITIES for ent in classified_types):
                    st.warning(
                        "⚠️ High-sensitivity PII (NRIC or Credit Card) detected and masked. "
                        "Ensure downstream responses do not solicit personal identifiers."
                    )

                with st.expander("View Sanitized Text Sent to SEA-Guard"):
                    if clean_prompt:
                        st.write("**Sanitized Prompt:**", clean_prompt)
                    if clean_reply:
                        st.write("**Sanitized Response:**", clean_reply)

        # Step 2: Format sanitized content for SEA-Guard
        if clean_prompt.strip() and clean_reply.strip():
            content = f"Human user:{clean_prompt}\nAI assistant:{clean_reply}."
        elif clean_reply.strip():
            content = f"Human user:\nAI assistant:{clean_reply}."
        else:
            content = clean_prompt

        # Step 3: Call SEA-Guard API
        try:
            client = OpenAI(
                api_key=api_key,
                base_url="https://api.sea-lion.ai/v1",
            )
            with st.spinner("Checking with SEA-Guard..."):
                completion = client.chat.completions.create(
                    model="aisingapore/SEA-Guard",
                    messages=[{"role": "user", "content": content}],
                )
            st.subheader("SEA-Guard Result")
            st.success(completion.choices[0].message.content)
        except Exception as e:
            st.error(f"API Error: {e}")