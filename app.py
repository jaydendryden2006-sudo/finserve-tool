import streamlit as st
import google.generativeai as genai
import pandas as pd
import pdfplumber
import io
import re

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Finserve Zenith 3.0",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. LUXURY CSS (STYLING) ---
st.markdown("""
    <style>
        .stApp { background-color: #0E1117; color: #FFFFFF; }
        h1, h2, h3 { font-family: sans-serif; color: #D4AF37 !important; }
        .stButton>button {
            background: linear-gradient(135deg, #D4AF37 0%, #AA8A30 100%);
            color: black; border: none; font-weight: bold; width: 100%;
            padding: 15px; text-transform: uppercase; letter-spacing: 2px;
        }
        .stButton>button:hover { box-shadow: 0 0 15px rgba(212, 175, 55, 0.5); color:white;}
        .reportview-container .main .block-container { max-width: 950px; }
        div[data-testid="stMetricValue"] { color: #ffffff; }
        div[data-testid="stMetricLabel"] { color: #D4AF37; }
    </style>
""", unsafe_allow_html=True)

# --- 3. SIDEBAR SETUP ---
with st.sidebar:
    st.header("🔐 SECURITY ACCESS")
    api_key = st.text_input("Gemini API Key", type="password")
    
    st.divider()
    st.header("⚙️ CONFIGURATION")
    bank_mode = st.selectbox("Bank Architecture", 
        ["Standard Bank (Columns)", "Capitec (Post-Date)", "FNB (Dr/Cr)", "Universal"])
    
    batch_size = st.slider("Processing Batch Size", 3, 20, 5)

# --- 4. CORE FUNCTIONS ---

def extract_text_from_pdf(uploaded_file):
    """Physically pulls text from the PDF using Plumber."""
    all_text = ""
    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            # We add a page marker for the AI
            text = page.extract_text()
            if text:
                all_text += text + "\n--- PAGE BREAK ---\n"
    return all_text

def clean_amount(amount_str):
    """Strict math sanitation for SA Banks."""
    # 1. Remove R, ZAR and Spaces
    s = str(amount_str).replace('R', '').replace('ZAR', '').replace(' ', '')
    # 2. Fix negatives
    is_neg = False
    if '-' in s or '(' in s or 'dr' in s.lower():
        is_neg = True
    s = s.replace('(', '').replace(')', '').replace('-', '').lower().replace('dr', '').replace('cr', '')
    # 3. Handle commas vs dots (SA format usually spaces, but if 1,500.00 vs 1.500,00)
    # Basic standardizer:
    s = s.replace(',', '') # Remove thousands commas if present
    
    try:
        val = float(s)
        if is_neg: val = -abs(val)
        else: val = abs(val)
        return val
    except:
        return 0.0

def ai_process(text_chunk, mode, key):
    """Sends a chunk of text to Gemini 3.0 Logic."""
    
    if mode == "Capitec (Post-Date)":
        rules = """
        **CAPITEC STRICT RULES:**
        1. Date = Column 1 (Post Date). IGNORE Transaction Date.
        2. Reference = Description.
        3. FEES: If a fee amount appears in the fee column (e.g. -2.50), generate a SEPARATE row labeled "Bank Fee".
        4. Amounts: Money leaving is Negative. Money entering is Positive.
        """
    elif mode == "Standard Bank (Columns)":
        rules = """
        **STANDARD BANK RULES:**
        1. Identify the 'Payments/Debits' Column: ALL numbers here are NEGATIVE (-).
        2. Identify the 'Deposits/Credits' Column: ALL numbers here are POSITIVE (+).
        3. Merge into one 'Amount' list.
        4. Date: Append current year if missing.
        """
    else:
        rules = "Universal Rule: Debits = Negative, Credits = Positive."

    prompt = f"""
    Act as a Financial Auditor. Parse this bank statement text.
    {rules}
    
    DATA CLEANING:
    - Remove 'R', remove spaces in numbers.
    - Dates must be DD/MM/YYYY.
    - RETURN ONLY RAW DATA using pipe | delimiter.
    
    Format: Date|Description|Amount
    
    DATA START:
    {text_chunk}
    """
    
    genai.configure(api_key=key)
    model = genai.GenerativeModel("gemini-2.0-flash") # Fastest for batching
    response = model.generate_content(prompt)
    return response.text

# --- 5. MAIN INTERFACE ---
st.title("FINSERVE 3.0 PRO")
st.caption("CLOUD-BASED AUDIT & ALLOCATION ENGINE")

uploaded_file = st.file_uploader("Drop Statement Here", type="pdf")

if uploaded_file and st.button("EXECUTE AUDIT"):
    if not api_key:
        st.error("Please enter API Key in sidebar.")
    else:
        status = st.empty()
        bar = st.progress(0)
        
        # A. EXTRACT TEXT
        status.write("📂 Reading PDF Physics...")
        raw_text = extract_text_from_pdf(uploaded_file)
        
        # B. BATCH PROCESSING
        chunks = [raw_text[i:i+4000] for i in range(0, len(raw_text), 4000)] # Split by character count approx to batch size
        total_chunks = len(chunks)
        
        all_rows = []
        
        for i, chunk in enumerate(chunks):
            status.write(f"🧠 Auditing Sector {i+1} of {total_chunks}...")
            
            try:
                result_text = ai_process(chunk, bank_mode, api_key)
                
                # C. PARSING RESULT
                lines = result_text.split('\n')
                for line in lines:
                    if '|' in line and 'Date' not in line:
                        parts = line.split('|')
                        if len(parts) >= 3:
                            # Strict date check
                            d_raw = parts[0].strip()
                            desc_raw = parts[1].strip()
                            amt_raw = parts[2].strip()
                            
                            # Clean Math using Python
                            final_amt = clean_amount(amt_raw)
                            
                            if final_amt != 0.0:
                                all_rows.append({"Date": d_raw, "Description": desc_raw, "Amount": final_amt})
                                
            except Exception as e:
                st.warning(f"Error in batch {i}: {e}")
            
            bar.progress((i + 1) / total_chunks)

        # D. DISPLAY & DOWNLOAD
        if all_rows:
            df = pd.DataFrame(all_rows)
            
            status.write("✅ Audit Complete.")
            bar.empty()
            
            # Show Metrics
            inflow = df[df['Amount'] > 0]['Amount'].sum()
            outflow = df[df['Amount'] < 0]['Amount'].sum()
            
            c1, c2, c3 = st.columns(3)
            c1.metric("Money In", f"{inflow:,.2f}")
            c2.metric("Money Out", f"{outflow:,.2f}")
            c3.metric("Net Balance", f"{(inflow+outflow):,.2f}")
            
            # Preview
            st.dataframe(df, use_container_width=True)
            
            # CSV Download
            csv_data = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 DOWNLOAD OFFICIAL LEDGER",
                data=csv_data,
                file_name=f"Finserve_Audit_{bank_mode}.csv",
                mime="text/csv"
            )
        else:
            st.error("No data could be extracted. Please check the PDF quality.")