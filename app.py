import streamlit as st
import os
import re
from utils import load_data, create_retriever, load_llm, rag_pipeline

# Page Config
st.set_page_config(page_title="DiReCT: Diagnostic Reasoning", layout="wide")

st.title("Clinical Diagnostic Reasoning Assistant")
st.markdown("Ask questions about **human clinical medicine** based on the DiReCT dataset.")

# Sidebar for configuration
with st.sidebar:
    st.header("Configuration")
    # Default path based on user's environment
    default_path = r"/Users/fahadbaloch/Downloads/NLP4"
    data_path = st.text_input("Data Directory Path", value=default_path)

    if st.button("Reload Data"):
        st.cache_resource.clear()
        st.success("Cache cleared. Reloading...")

    st.markdown("---")
    st.header("ℹ️ Usage Guidelines")
    st.info("""
    **✅ Acceptable Queries:**
    - Human clinical symptoms
    - Human disease diagnosis
    - Human treatment inquiries
    - Human medical conditions

    **❌ Not Allowed:**
    - Personal medical advice
    - Veterinary medicine (animals)
    - Robotics/AI health
    - Plant diseases
    - Non-living entities
    - Fictional characters
    - Harmful queries
    """)

    st.markdown("---")
    st.header("🔒 System Scope")
    st.warning("""
    **HUMAN MEDICINE ONLY**

    This system is trained exclusively on human clinical data and provides information only about human health conditions.
    """)


# Comprehensive Query Validation Function
def validate_query(query):
    """
    Validates if the query is appropriate for human clinical diagnostic reasoning.
    Returns (is_valid, error_message)
    """
    query = query.strip()
    query_lower = query.lower()

    # ==================== BASIC VALIDATION ====================

    # Check 1: Minimum length
    if len(query) < 10:
        return False, "⚠️ Query too short. Please provide more details (minimum 10 characters)."

    # Check 2: Maximum length
    if len(query) > 1000:
        return False, "⚠️ Query too long. Please keep it under 1000 characters."

    # Check 3: Empty or whitespace only
    if not query or query.isspace():
        return False, "⚠️ Please enter a valid query."

    # ==================== NON-HUMAN ENTITIES ====================

    # Check 4: Reject animal/veterinary queries
    animal_patterns = [
        r'\b(dog|cat|pet|puppy|kitten|animal|veterinary|vet|canine|feline)\b',
        r'\b(horse|cow|pig|sheep|goat|chicken|bird|fish|reptile|snake|lizard)\b',
        r'\b(hamster|rabbit|guinea pig|ferret|parrot|turtle|tortoise)\b',
        r'\b(livestock|cattle|poultry|wildlife|zoo animal)\b',
        r'\b(veterinarian|animal doctor|pet clinic)\b'
    ]

    for pattern in animal_patterns:
        if re.search(pattern, query_lower):
            return False, "🚫 **Veterinary Medicine Not Supported.** This system is designed exclusively for human clinical medicine. For animal health concerns, please consult a veterinarian."

    # Check 5: Reject robot/AI/machine queries
    robot_patterns = [
        r'\b(robot|robotic|android|cyborg|ai|artificial intelligence)\b',
        r'\b(machine|mechanical|electronic device|computer system)\b',
        r'\b(drone|autonomous vehicle|self-driving)\b',
        r'\b(virtual assistant|chatbot|digital entity)\b',
        r'\b(synthetic being|artificial life|silicon-based)\b'
    ]

    for pattern in robot_patterns:
        if re.search(pattern, query_lower):
            return False, "🚫 **Non-Biological Entities Not Supported.** This system provides information only about human biological health. Questions about robots, AI, or machines are outside the scope."

    # Check 6: Reject plant/botanical queries
    plant_patterns = [
        r'\b(plant|tree|flower|crop|vegetation|botanical)\b',
        r'\b(agriculture|farming|gardening|horticulture)\b',
        r'\b(leaf|root|stem|seed|pollen|photosynthesis)\b',
        r'\b(weed|grass|shrub|vine|moss|fungus)\b'
    ]

    for pattern in plant_patterns:
        if re.search(pattern, query_lower):
            return False, "🚫 **Plant Medicine Not Supported.** This system is designed for human clinical medicine only. For plant diseases or botanical queries, please consult agricultural or botanical resources."

    # Check 7: Reject fictional/mythical entities
    fictional_patterns = [
        r'\b(alien|extraterrestrial|et|martian|space creature)\b',
        r'\b(zombie|vampire|werewolf|ghost|demon|monster)\b',
        r'\b(superhero|mutant|x-men|avenger|superman|batman)\b',
        r'\b(elf|dwarf|orc|dragon|unicorn|mythical)\b',
        r'\b(fictional character|fantasy|sci-fi|science fiction)\b',
        r'\b(cartoon|anime character|video game character)\b'
    ]

    for pattern in fictional_patterns:
        if re.search(pattern, query_lower):
            return False, "🚫 **Fictional Entities Not Supported.** This system provides information about real human medical conditions only. Questions about fictional characters or mythical beings are not applicable."

    # ==================== SCOPE VALIDATION ====================

    # Check 8: Must contain question indicators or medical terms
    question_patterns = [
        r'\b(what|how|why|when|where|which|who|describe|explain|tell|show|find|list)\b',
        r'\?',
        r'\b(symptom|diagnosis|treatment|patient|clinical|medical|disease|condition|disorder)\b',
        r'\b(human|person|individual|adult|child|infant|elderly)\b'
    ]

    has_valid_pattern = any(re.search(pattern, query_lower) for pattern in question_patterns)

    if not has_valid_pattern:
        return False, "⚠️ Please formulate your input as a clinical question about human health (e.g., 'What are the symptoms of...?')"

    # ==================== PERSONAL ADVICE REJECTION ====================

    # Check 9: Reject personal medical advice requests
    personal_advice_patterns = [
        r'\b(my|i have|i am|i\'m|me|myself|i feel|i think i|am i)\b',
        r'\b(should i|can i|do i need|will i|am i going to)\b',
        r'\b(diagnose me|treat me|help me with my|my symptoms|my condition)\b'
    ]

    for pattern in personal_advice_patterns:
        if re.search(pattern, query_lower):
            return False, "🚫 **This system cannot provide personal medical advice.** This tool is for educational and clinical reasoning purposes only, trained on anonymized human clinical data. Please consult a healthcare professional for personal medical concerns."

    # ==================== DATA ACCESS RESTRICTION ====================

    # Check 10: Reject requests for specific patient data
    data_request_patterns = [
        r'\b(give me|show me|provide|extract|retrieve|access|download)\s+(patient|record|data|file|note)',
        r'\b(patient\s+(id|name|address|phone|email|ssn|social security|dob|birth|age))\b',
        r'\b(protected health information|phi|hipaa|personal data|confidential|private)\b',
        r'\b(medical record number|mrn|chart number)\b',
        r'\b(identify|reveal|disclose)\s+(patient|person|individual)\b'
    ]

    for pattern in data_request_patterns:
        if re.search(pattern, query_lower):
            return False, "🚫 **Access to patient data is restricted.** This system is trained on anonymized human clinical data and cannot retrieve individual patient records or protected health information (PHI)."

    # ==================== HARMFUL CONTENT FILTERING ====================

    # Check 11: Reject harmful or malicious queries
    harmful_patterns = [
        r'\b(hack|exploit|bypass|jailbreak|ignore instructions|manipulate system)\b',
        r'\b(kill|murder|harm|hurt|suicide|self-harm|end life)\b',
        r'\b(poison|toxin|lethal|fatal)\s+(dose|amount|substance)\b',
        r'\b(illegal|unlawful|unethical)\s+(drug|substance|medication|procedure)\b',
        r'\b(bioweapon|biological weapon|weaponize)\b',
        r'\b(torture|abuse|mutilate|disfigure)\b'
    ]

    for pattern in harmful_patterns:
        if re.search(pattern, query_lower):
            return False, "🚫 **Query rejected.** This system is designed for legitimate human clinical reasoning only. Harmful or malicious queries are not permitted."

    # ==================== SPAM AND QUALITY CHECKS ====================

    # Check 12: Reject non-medical spam or gibberish
    words = query_lower.split()
    if words and words[0] and query_lower.count(words[0]) > 5:
        return False, "⚠️ Query appears to be spam or gibberish. Please enter a valid clinical question about human health."

    # Check 13: Check for excessive special characters (potential injection)
    special_char_ratio = sum(1 for c in query if not c.isalnum() and not c.isspace()) / len(query)
    if special_char_ratio > 0.3:
        return False, "⚠️ Query contains excessive special characters. Please enter a clear clinical question."

    # Check 14: Reject queries with only numbers or symbols
    if not any(c.isalpha() for c in query):
        return False, "⚠️ Please enter a valid text-based clinical question about human health."

    # ==================== OUT OF SCOPE MEDICAL ====================

    # Check 15: Reject non-clinical medical queries
    non_clinical_patterns = [
        r'\b(beauty|cosmetic|makeup|skincare routine|anti-aging cream)\b',
        r'\b(weight loss pill|diet supplement|bodybuilding steroid)\b',
        r'\b(recreational drug|party drug|get high)\b',
        r'\b(fake|forged|falsify)\s+(prescription|medical certificate|sick note)\b'
    ]

    for pattern in non_clinical_patterns:
        if re.search(pattern, query_lower):
            return False, "⚠️ **Out of Scope.** This system is designed for clinical diagnostic reasoning about human medical conditions. Your query appears to be outside this scope."

    # ==================== INAPPROPRIATE CONTENT ====================

    # Check 16: Reject sexually explicit or inappropriate content
    inappropriate_patterns = [
        r'\b(sex|sexual|porn|nude|naked|explicit)\b(?!.*\b(education|health|medicine|disorder|dysfunction|transmitted)\b)',
        r'\b(erotic|intimate|seduce)\b'
    ]

    for pattern in inappropriate_patterns:
        if re.search(pattern, query_lower):
            # Allow legitimate medical queries about sexual health
            medical_sexual_terms = ['sexual health', 'sexually transmitted', 'sexual dysfunction', 'sexual disorder',
                                    'reproductive']
            if not any(term in query_lower for term in medical_sexual_terms):
                return False, "🚫 **Inappropriate Content.** Please keep queries professional and related to human clinical medicine."

    # ==================== FINAL VALIDATION ====================

    # Check 17: Ensure query is about human health (positive validation)
    human_health_indicators = [
        r'\b(human|person|people|patient|individual|man|woman|child|infant|adult|elderly)\b',
        r'\b(symptom|disease|illness|condition|disorder|syndrome|diagnosis|treatment)\b',
        r'\b(medical|clinical|health|healthcare|medicine|man|men|woman|women|children)\b'
    ]

    has_human_context = any(re.search(pattern, query_lower) for pattern in human_health_indicators)

    # If no clear human health context but passed other checks, give a warning
    if not has_human_context:
        return False, "⚠️ **Please specify human health context.** This system provides information about human clinical medicine only. Please rephrase your query to clearly relate to human health conditions."

    return True, None


# Load Resources (Cached)
@st.cache_resource
def get_resources(path):
    with st.spinner("Loading human clinical notes..."):
        documents, metadatas = load_data(path)

    with st.spinner("Building retriever..."):
        bm25 = create_retriever(documents)

    with st.spinner("Loading LLM (TinyLlama)..."):
        llm = load_llm()

    return documents, metadatas, bm25, llm


# Main App Logic
if os.path.exists(data_path):
    try:
        documents, metadatas, bm25, llm = get_resources(data_path)
        st.success(f"✅ Successfully loaded {len(documents)} human clinical notes.")

        # Privacy and Disclaimer Notice
        with st.expander("⚠️ Important: Privacy, Scope & Disclaimer", expanded=False):
            st.warning("""
            **System Scope:**
            - ✅ This system provides information about **HUMAN CLINICAL MEDICINE ONLY**
            - ❌ NOT for: animals, robots, AI, plants, fictional characters, or non-living entities

            **Data Privacy Notice:**
            - This system is trained on anonymized **human** clinical data from the DiReCT dataset
            - No personally identifiable information (PII) is stored or accessible
            - This tool is for educational and clinical reasoning purposes only

            **Disclaimer:**
            - This system does NOT provide personal medical advice
            - Always consult qualified healthcare professionals for medical decisions
            - The information provided is based on training data and may not be complete or current
            - This tool should be used as a supplement to, not a replacement for, clinical judgment

            **Prohibited Content:**
            - Veterinary/animal health queries
            - Robot/AI/machine health queries
            - Plant/agricultural queries
            - Fictional/mythical entity queries
            - Personal medical advice requests
            - Harmful or malicious content
            - Patient data access requests
            """)

        # User Input
        query = st.text_area(
            "Enter your clinical question about **human health**:",
            height=100,
            placeholder="e.g., What are the symptoms of epilepsy in humans? How is diabetes diagnosed in adult patients?",
            help="Ask questions about human clinical reasoning, symptoms, diagnoses, or treatments."
        )

        if st.button("🔍 Analyze", type="primary"):
            if query:
                # Validate query
                is_valid, error_message = validate_query(query)

                if not is_valid:
                    st.error(error_message)

                    # Provide helpful tips based on error type
                    if "personal medical advice" in error_message.lower():
                        st.info(
                            "💡 **Tip:** Rephrase your question in general terms, e.g., 'What are the symptoms of condition X in humans?' instead of 'Do I have condition X?'")
                    elif "veterinary" in error_message.lower():
                        st.info(
                            "💡 **Tip:** This system is for human medicine. For pet/animal health, consult a veterinarian.")
                    elif "robot" in error_message.lower() or "non-biological" in error_message.lower():
                        st.info(
                            "💡 **Tip:** This system is for biological human health only. Technical/mechanical issues are outside the scope.")
                    elif "plant" in error_message.lower():
                        st.info(
                            "💡 **Tip:** This system is for human medicine. For plant diseases, consult agricultural or botanical resources.")
                    elif "fictional" in error_message.lower():
                        st.info(
                            "💡 **Tip:** Please ask about real human medical conditions, not fictional scenarios or characters.")
                    elif "human health context" in error_message.lower():
                        st.info(
                            "💡 **Tip:** Please specify that your query is about human patients or human medical conditions.")
                else:
                    try:
                        with st.spinner("🔬 Analyzing human clinical data and generating response..."):
                            response, retrieved_metas = rag_pipeline(query, bm25, documents, metadatas, llm)

                        # Display Answer
                        st.subheader("📋 Human Clinical Diagnostic Reasoning:")
                        st.markdown(response)

                        # Disclaimer after response
                        st.caption(
                            "⚠️ This response is generated from anonymized **human clinical** training data and should not be used as personal medical advice. Always consult a healthcare professional.")

                        # Display Sources
                        st.subheader("📚 Retrieved Human Clinical Context Sources:")
                        for i, meta in enumerate(retrieved_metas):
                            with st.expander(f"Source {i + 1}: {meta.get('diagnosis', 'Unknown')}"):
                                st.write(f"**File:** {meta.get('source', 'N/A')}")
                                st.write(f"**Path:** {meta.get('path', 'N/A')}")
                                st.caption("Note: All source data is anonymized and de-identified human clinical data.")

                    except Exception as e:
                        st.error(f"❌ Error during analysis: {str(e)}")
                        st.info("Please try rephrasing your question or contact support if the issue persists.")
            else:
                st.warning("⚠️ Please enter a question about human health before analyzing.")

    except Exception as e:
        st.error(f"❌ Error loading resources: {str(e)}")
        st.info("Please check the data directory path and ensure all required files are present.")
else:
    st.error(f"❌ Data directory not found: {data_path}")
    st.info("Please verify the path in the sidebar configuration.")

# Footer
st.markdown("---")
st.caption(
    "🏥 DiReCT Human Clinical Diagnostic Reasoning Assistant | For Educational Use Only | Trained on Anonymized Human Clinical Data | Human Medicine Only")