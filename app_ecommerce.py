"""
E-Commerce Clothing Classifier - Complete Dashboard
====================================================

AI-Powered Product Categorization System

Run with: streamlit run app_ecommerce.py
"""

import streamlit as st
import os
from pathlib import Path
import time
from batch_organizer import BatchOrganizer
import pandas as pd
import plotly.graph_objects as go
import numpy as np
from PIL import Image

# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="E-Commerce Clothing Classifier",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================

st.markdown("""
<style>
    /* Main styling */
    .main {padding: 1.5rem;}
    h1 {color: #1f77b4; font-weight: 700; margin-bottom: 0.3rem;}
    h2 {color: #2c3e50; font-weight: 600; margin-top: 1rem; margin-bottom: 0.5rem;}
    h3 {margin-bottom: 0.5rem;}
    
    /* Progress bar */
    .stProgress > div > div > div {background-color: #1f77b4;}
    
    /* Success box */
    .success-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin: 1.5rem 0;
        text-align: center;
    }
    
    /* Reduce spacing between elements */
    .element-container {margin-bottom: 0.5rem;}
    div[data-testid="stVerticalBlock"] > div {gap: 0.5rem;}
    
    /* Footer */
    .footer {
        text-align: center;
        color: #7f8c8d;
        padding: 2rem 0;
        margin-top: 3rem;
        border-top: 1px solid #ecf0f1;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_MODEL_PATH = r"C:\Users\My PC\Documents\clothing_classifier\models\multilabel_7cat_20260103_171031_best.keras"

CATEGORIES = [
    'women_tops',
    'women_dresses',
    'women_sweatshirts',
    'women_jackets',
    'women_jumpsuits',
    'men_tshirts',
    'men_shirts'
]

CATEGORY_ICONS = {
    'women_tops': '👚',
    'women_dresses': '👗',
    'women_sweatshirts': '🎽',
    'women_jackets': '🧥',
    'women_jumpsuits': '👖',
    'men_tshirts': '👕',
    'men_shirts': '👔',
    'unidentified': '⚠️'
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def count_images_in_folder(folder_path):
    """Count valid image files in folder"""
    if not os.path.exists(folder_path):
        return 0
    
    valid_extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
    try:
        count = len([
            f for f in os.listdir(folder_path)
            if os.path.splitext(f)[1] in valid_extensions
        ])
        return count
    except:
        return 0

def create_category_chart(results):
    """Create interactive bar chart of category distribution"""
    
    # Count by category
    category_counts = {}
    for result in results:
        if result.get('success'):
            cat = result.get('destination_folder', 'unknown')
            category_counts[cat] = category_counts.get(cat, 0) + 1
    
    # Prepare data
    categories = list(category_counts.keys())
    counts = list(category_counts.values())
    total = sum(counts) if counts else 1
    percentages = [c/total*100 for c in counts]
    
    # Create figure
    fig = go.Figure()
    
    colors = ['#2ecc71' if cat != 'unidentified' else '#e74c3c' for cat in categories]
    
    fig.add_trace(go.Bar(
        x=categories,
        y=counts,
        text=[f"<b>{c}</b><br>({p:.1f}%)" for c, p in zip(counts, percentages)],
        textposition='outside',
        textfont=dict(size=14, color='black', family='Arial Black'),
        marker=dict(color=colors, line=dict(color='#2c3e50', width=2)),
        hovertemplate='<b>%{x}</b><br>Count: %{y}<br>Percentage: %{text}<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            'text': '📊 Category Distribution',
            'font': {'size': 22, 'color': '#2c3e50', 'family': 'Arial Black'}
        },
        xaxis_title='Category',
        yaxis_title='Number of Products',
        xaxis=dict(
            tickangle=-45,
            tickfont=dict(size=13, color='black', family='Arial'),
            title_font=dict(size=15, family='Arial Black')
        ),
        yaxis=dict(
            tickfont=dict(size=13, color='black'),
            title_font=dict(size=15, family='Arial Black')
        ),
        height=500,
        plot_bgcolor='white',
        paper_bgcolor='white',
        showlegend=False,
        margin=dict(b=120)
    )
    
    return fig

def create_scores_chart(predictions, categories, threshold):
    """Create bar chart for single image predictions"""
    
    fig = go.Figure()
    
    colors = ['#2ecc71' if p > threshold else '#95a5a6' for p in predictions]
    
    fig.add_trace(go.Bar(
        y=categories,
        x=predictions,
        orientation='h',
        marker=dict(color=colors, line=dict(color='#2c3e50', width=2)),
        text=[f'<b>{p:.1%}</b>' for p in predictions],
        textposition='outside',
        textfont=dict(size=13, color='black', family='Arial Black'),
        hovertemplate='<b>%{y}</b><br>Confidence: %{x:.1%}<extra></extra>'
    ))
    
    fig.add_vline(
        x=threshold, 
        line_dash="dash", 
        line_color="red", 
        line_width=3,
        annotation_text=f"Threshold: {threshold:.0%}",
        annotation_position="top",
        annotation_font=dict(size=14, color='red', family='Arial Black')
    )
    
    fig.update_layout(
        title={
            'text': '📊 All Category Scores',
            'font': {'size': 20, 'color': '#2c3e50', 'family': 'Arial Black'}
        },
        xaxis_title='Confidence Score',
        xaxis=dict(
            range=[0, 1.15],
            tickformat='.0%',
            tickfont=dict(size=12, color='black'),
            title_font=dict(size=14, family='Arial Black')
        ),
        yaxis=dict(
            categoryorder='total ascending',
            tickfont=dict(size=13, color='black', family='Arial'),
            title_font=dict(size=14, family='Arial Black')
        ),
        height=450,
        plot_bgcolor='white',
        paper_bgcolor='white',
        showlegend=False,
        margin=dict(l=20, r=80)
    )
    
    return fig

def preprocess_single_image(image, model, threshold):
    """Preprocess and predict single image"""
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array, verbose=0)[0]
    
    predicted_indices = np.where(predictions > threshold)[0]
    
    if len(predicted_indices) == 0:
        primary_idx = np.argmax(predictions)
        return CATEGORIES[primary_idx], predictions[primary_idx], predictions, False
    else:
        primary_idx = predicted_indices[0]
        multi = len(predicted_indices) > 1
        return CATEGORIES[primary_idx], predictions[primary_idx], predictions, multi

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Header
    st.markdown("# 🛍️ E-Commerce Clothing Classifier")
    st.markdown("### AI-Powered Product Categorization System")
    st.markdown("---")
    
    # ========================================================================
    # SIDEBAR
    # ========================================================================
    
    with st.sidebar:
        st.markdown("## 🎛️ CONTROL PANEL")
        st.markdown("")
        
        # Model path (hardcoded, not shown to user)
        model_path = DEFAULT_MODEL_PATH
        
        # Check model
        if not os.path.exists(model_path):
            st.error("❌ Model not found!")
            st.markdown("**Model Status:** ❌ Not Found")
            model_available = False
        else:
            st.markdown("**Model Status:** ✅ Active")
            model_available = True
        
        st.markdown("---")
        
        # Threshold slider
        st.markdown("### SENSITIVITY LEVEL")
        st.markdown("*How strict should AI be?*")
        
        threshold = st.slider(
            "Confidence Threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
            label_visibility="collapsed"
        )
        
        # Mode indicator
        if threshold < 0.4:
            mode_text = "🔍 Sensitive"
            mode_desc = "Will categorize more items"
        elif threshold <= 0.6:
            mode_text = "⚖️ Balanced"
            mode_desc = "Recommended setting"
        else:
            mode_text = "🎯 Strict"
            mode_desc = "Only confident predictions"
        
        st.markdown(f"""
        <div style='background:#f0f2f6; padding:1rem; border-radius:8px; text-align:center;'>
            <p style='margin:0; font-size:1.2rem; font-weight:bold; color:#1f77b4;'>{mode_text}</p>
            <p style='margin:0.5rem 0 0 0; font-size:0.9rem; color:#666;'>{mode_desc}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Features
        st.markdown("### FEATURES")
        
        keep_originals = st.checkbox("Keep original files", value=True, help="Create copies instead of moving files")
        create_csv = st.checkbox("Create CSV report", value=True, help="Generate detailed tags.csv file")
        create_summary = st.checkbox("Summary statistics", value=True, help="Generate summary report")
        
        st.markdown("---")
        
        # About
        st.markdown("### ABOUT THIS TOOL")
        st.markdown("""
        **7 clothing categories**  
        **96.7% accuracy**  
        **Multi-label capable**
        """)
    
    # ========================================================================
    # MODE SELECTOR
    # ========================================================================
    
    st.markdown("")
    mode = st.radio(
        "**Operating Mode:**",
        options=["📦 Batch Organizer", "📸 Single Image Classifier"],
        index=0,
        horizontal=True
    )
    
    st.markdown("---")
    
    # ========================================================================
    # SINGLE IMAGE MODE
    # ========================================================================
    
    if mode == "📸 Single Image Classifier":
        st.markdown("## 📸 Quick Product Classifier")
        st.markdown("*Test a single product photo*")
        st.markdown("")
        
        if not model_available:
            st.error("❌ Model not available. Please check model path in sidebar.")
            st.stop()
        
        # Load model
        if 'single_model' not in st.session_state:
            with st.spinner("Loading model..."):
                try:
                    st.session_state['single_model'] = __import__('tensorflow').keras.models.load_model(model_path)
                except Exception as e:
                    st.error(f"❌ Error loading model: {e}")
                    st.stop()
        
        model = st.session_state['single_model']
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload product image",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a single clothing product image"
        )
        
        if uploaded_file is not None:
            # Load image
            image = Image.open(uploaded_file).convert('RGB')
            
            col1, col2 = st.columns([1, 1.5])
            
            with col1:
                st.image(image, caption="Uploaded Image", use_container_width=True)
            
            with col2:
                with st.spinner("🔮 Analyzing product..."):
                    category, confidence, all_predictions, multi = preprocess_single_image(image, model, threshold)
                
                # Result box
                if multi:
                    st.markdown(f"""
                    <div style='background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); 
                                padding:1.5rem; border-radius:10px; color:white; margin:1rem 0;'>
                        <h3 style='margin:0; color:white;'>🎉 Multi-Label Detection!</h3>
                        <h2 style='margin:0.5rem 0; color:white;'>{CATEGORY_ICONS.get(category, '👕')} {category.replace('_', ' ').title()}</h2>
                        <p style='margin:0; font-size:1.2rem;'>Primary: {confidence:.1%} confidence</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style='background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); 
                                padding:1.5rem; border-radius:10px; color:white; margin:1rem 0;'>
                        <h3 style='margin:0; color:white;'>✅ Category Detected</h3>
                        <h2 style='margin:0.5rem 0; color:white;'>{CATEGORY_ICONS.get(category, '👕')} {category.replace('_', ' ').title()}</h2>
                        <p style='margin:0; font-size:1.2rem;'>{confidence:.1%} confidence</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Scores chart
            st.markdown("---")
            fig = create_scores_chart(all_predictions, CATEGORIES, threshold)
            st.plotly_chart(fig, use_container_width=True)
    
    # ========================================================================
    # BATCH MODE
    # ========================================================================
    
    else:
        st.markdown("## 📦 Batch Product Organizer")
        st.markdown("*Process your entire product catalog*")
        st.markdown("")
        
        if not model_available:
            st.error("❌ Model not available. Please check model path in sidebar.")
            st.stop()
        
        # Input/Output section
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 🔼 Import Your Products")
            st.markdown("")
            
            input_folder = st.text_input(
                "Product Folder Path:",
                value="",
                placeholder=r"C:\Users\My PC\Documents\test_photos",
                help="Enter the full path to your product images folder"
            )
            
            if input_folder:
                img_count = count_images_in_folder(input_folder)
                if img_count > 0:
                    st.success(f"✅ **{img_count} images found**")
                elif os.path.exists(input_folder):
                    st.warning("⚠️ No images found in folder")
                else:
                    st.error("❌ Folder not found")
        
        with col2:
            st.markdown("### 💾 Export Organized Catalog")
            st.markdown("")
            
            output_folder = st.text_input(
                "Output Folder Path:",
                value="",
                placeholder=r"C:\Users\My PC\Documents\organized_clothing",
                help="Where to save your organized products"
            )
            
            if output_folder:
                if os.path.exists(output_folder):
                    st.info("ℹ️ Folder exists - will add contents to it")
                else:
                    st.info("ℹ️ Folder will be created")
        
        st.markdown("---")
        
        # Process button
        col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
        
        with col_btn2:
            can_process = (
                input_folder and 
                output_folder and 
                os.path.exists(input_folder) and 
                count_images_in_folder(input_folder) > 0
            )
            
            process_button = st.button(
                "🚀 Organize Products",
                type="primary",
                use_container_width=True,
                disabled=not can_process
            )
        
        # Processing
        if process_button:
            st.markdown("---")
            st.markdown("## ⚡ Organizing Your Catalog...")
            
            # Progress containers
            progress_bar = st.progress(0)
            status_container = st.empty()
            current_container = st.empty()
            time_container = st.empty()
            
            # Load model
            with st.spinner("Loading model..."):
                organizer = BatchOrganizer(model_path, threshold=threshold)
            
            # Progress callback
            start_time = time.time()
            
            def update_progress(current, total, filename):
                progress = current / total
                progress_bar.progress(progress)
                
                status_container.markdown(f"**Processing: {current}/{total} ({progress*100:.1f}%)**")
                current_container.markdown(f"📄 Current: `{filename}`")
                
                elapsed = time.time() - start_time
                if current > 0:
                    avg_time = elapsed / current
                    remaining = avg_time * (total - current)
                    time_container.markdown(
                        f"⏱️ Elapsed: {int(elapsed//60)}m {int(elapsed%60)}s | "
                        f"Est. remaining: ~{int(remaining//60)}m {int(remaining%60)}s"
                    )
            
            # Process
            results = organizer.process_folder(
                input_folder,
                output_folder,
                copy_mode=keep_originals,
                progress_callback=update_progress
            )
            
            # Results
            if results and results.get('success'):
                st.markdown("---")
                
                # Success message
                st.markdown(f"""
                <div class='success-box'>
                    <h2 style='color:white; margin:0;'>🎉 YOUR CATALOG IS READY!</h2>
                    <p style='margin:1rem 0 0 0; font-size:1.3rem;'>
                        Processed {results['total_processed']} products in {results['processing_time']}
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                # Metrics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Products Organized", results['total_processed'])
                with col2:
                    st.metric("Processing Time", results['processing_time'])
                with col3:
                    multi_count = len([r for r in results['results'] if r.get('multi_label')])
                    st.metric("Multi-Label Items", multi_count)
                with col4:
                    unid_count = len([r for r in results['results'] if r.get('destination_folder') == 'unidentified'])
                    st.metric("Need Review", unid_count)
                
                # Chart
                st.markdown("### 📊 Final Category Distribution")
                fig = create_category_chart(results['results'])
                st.plotly_chart(fig, use_container_width=True)
                
                # Downloads
                st.markdown("---")
                st.markdown("## 📥 Download Your Catalog")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    if create_csv and os.path.exists(results['csv_path']):
                        with open(results['csv_path'], 'rb') as f:
                            st.download_button(
                                "⬇️ Download tags.csv",
                                data=f,
                                file_name="tags.csv",
                                mime="text/csv",
                                use_container_width=True
                            )
                
                with col2:
                    if create_summary and os.path.exists(results['report_path']):
                        with open(results['report_path'], 'rb') as f:
                            st.download_button(
                                "⬇️ Download Summary Report",
                                data=f,
                                file_name="summary_report.txt",
                                mime="text/plain",
                                use_container_width=True
                            )
                
                # Detailed table
                with st.expander("📋 View Detailed Results", expanded=False):
                    table_data = []
                    for r in results['results']:
                        if r.get('success'):
                            table_data.append({
                                'Original': r['original_filename'],
                                'New Name': r['new_filename'],
                                'Category': r['destination_folder'],
                                'Confidence': f"{r['primary_confidence']:.1%}",
                                'Multi-Label': '✅' if r['multi_label'] else '❌'
                            })
                    
                    df = pd.DataFrame(table_data)
                    st.dataframe(df, use_container_width=True, height=400)
            
            else:
                st.error("❌ Processing failed! Check console for errors.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div class='footer'>
        <p style='margin:0; font-weight:600; font-size:1.1rem;'>University of Europe for Applied Sciences</p>
        <p style='margin:0.3rem 0 0 0;'>Advanced Research Methodology Project</p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# RUN APP
# ============================================================================

if __name__ == "__main__":
    main()
