import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- PAGE CONFIG ---
st.set_page_config(page_title="Linear Regression Visualizer", layout="wide")

st.title("🎓 Linear Regression: How Models Learn")
st.markdown("""
This app visualizes how a Linear Regression model finds the best fit line by minimizing the **Mean Squared Error (MSE)** using **Gradient Descent**.
""")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("1. Dataset Settings")
n_points = st.sidebar.slider("Number of points", 10, 100, 50)
noise_level = st.sidebar.slider("Noise Level", 0.0, 5.0, 1.0)
add_outliers = st.sidebar.checkbox("Add Outliers")

st.sidebar.header("2. Model Hyperparameters")
learning_rate = st.sidebar.select_slider("Learning Rate (α)", options=[0.0001, 0.001, 0.01, 0.1, 0.5])
epochs = st.sidebar.slider("Training Epochs", 10, 500, 100)

# --- DATA GENERATION ---
np.random.seed(42)
X = np.linspace(0, 10, n_points)
# True relationship: y = 2x + 1
y = 2 * X + 1 + np.random.normal(0, noise_level, n_points)

if add_outliers:
    y[0:3] = y[0:3] + 20  # Add high-leverage outliers

# --- MATH UTILS ---
def compute_mse(m, b, X, y):
    predictions = m * X + b
    return np.mean((y - predictions)**2)

def run_gradient_descent(X, y, lr, epochs):
    m, b = 0.0, 0.0
    history = []
    for i in range(epochs):
        predictions = m * X + b
        error = predictions - y
        
        # Gradients
        dm = (2/len(X)) * np.dot(error, X)
        db = (2/len(X)) * np.sum(error)
        
        m -= lr * dm
        b -= lr * db
        loss = compute_mse(m, b, X, y)
        history.append((m, b, loss))
    return m, b, history

# --- TABS ---
tab1, tab2, tab3, tab4 = st.tabs(["Manual Fitting", "Error Visualization", "Loss Landscape", "Gradient Descent"])

# TAB 1 & 2: MANUAL FIT & RESIDUALS
with tab1:
    st.subheader("Manual Parameter Tuning")
    col1, col2 = st.columns([1, 3])
    
    with col1:
        m_slider = st.slider("Slope (m)", -5.0, 5.0, 0.0, step=0.1)
        b_slider = st.slider("Intercept (b)", -10.0, 10.0, 0.0, step=0.1)
        current_mse = compute_mse(m_slider, b_slider, X, y)
        st.metric("Current MSE", f"{current_mse:.4f}")
        
    with col2:
        fig = go.Figure()
        # Scatter data
        fig.add_trace(go.Scatter(x=X, y=y, mode='markers', name='Data'))
        # Regression Line
        line_x = np.array([0, 10])
        line_y = m_slider * line_x + b_slider
        fig.add_trace(go.Scatter(x=line_x, y=line_y, mode='lines', name='Model', line=dict(color='red')))
        
        # Residuals (Vertical lines)
        for i in range(len(X)):
            fig.add_trace(go.Scatter(
                x=[X[i], X[i]], y=[y[i], m_slider*X[i] + b_slider],
                mode='lines', line=dict(color='gray', width=1, dash='dot'),
                showlegend=False, opacity=0.4
            ))
            
        fig.update_layout(title="Interactive Line Fitting", xaxis_title="X", yaxis_title="y")
        st.plotly_chart(fig, use_container_width=True)

# TAB 3: LOSS LANDSCAPE (3D Surface)
with tab3:
    st.subheader("The Parameter Space")
    m_range = np.linspace(-2, 6, 40)
    b_range = np.linspace(-5, 8, 40)
    M, B = np.meshgrid(m_range, b_range)
    Z = np.array([compute_mse(m, b, X, y) for m, b in zip(np.ravel(M), np.ravel(B))]).reshape(M.shape)
    
    fig_surface = go.Figure(data=[go.Surface(z=Z, x=m_range, y=b_range, colorscale='Viridis', opacity=0.8)])
    # Mark current slider position
    fig_surface.add_trace(go.Scatter3d(x=[m_slider], y=[b_slider], z=[current_mse], 
                                     mode='markers', marker=dict(size=10, color='red')))
    
    fig_surface.update_layout(scene=dict(xaxis_title='Slope (m)', yaxis_title='Intercept (b)', zaxis_title='MSE Loss'))
    st.plotly_chart(fig_surface, use_container_width=True)

# TAB 4: GRADIENT DESCENT ANIMATION
with tab4:
    st.subheader("Watch the Model Learn")
    if st.button("Start Optimization"):
        final_m, final_b, history = run_gradient_descent(X, y, learning_rate, epochs)
        
        # Convergence Plot
        losses = [h[2] for h in history]
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(y=losses, mode='lines', name='Loss'))
        fig_loss.update_layout(title="Loss Convergence", xaxis_title="Epoch", yaxis_title="MSE")
        st.plotly_chart(fig_loss, use_container_width=True)
        
        st.success(f"Converged to: y = {final_m:.2f}x + {final_b:.2f}")
    else:
        st.info("Click the button to run Gradient Descent based on sidebar settings.")