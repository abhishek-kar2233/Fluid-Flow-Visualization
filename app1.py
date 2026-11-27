
import streamlit as st
import numpy as np
import plotly.graph_objects as go
from scipy.special import erfc

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fluid Flow Visualization Lab",
    page_icon="🌊",
    layout="wide"
)

st.title("🌊 Fluid Flow Visualization Lab")
st.markdown(
    "Interactive analytical solutions of classical "
    "fluid mechanics problems."
)

# =========================================================
# FLOW SELECTION
# =========================================================

flow = st.sidebar.selectbox(
    "Select Flow Configuration",
    [
        "Plane Poiseuille Flow",
        "Couette Flow",
        "Hagen-Poiseuille Flow",
        "Stokes First Problem",
        "Couette-Poiseuille Flow",
        "Rectangular Duct Flow"
    ]
)

st.sidebar.divider()
st.sidebar.header("Physical Parameters")

# Common parameters
mu = st.sidebar.number_input(
    "Dynamic viscosity μ (Pa·s)",
    min_value=0.000001,
    value=0.001,
    format="%.6f"
)

rho = st.sidebar.number_input(
    "Density ρ (kg/m³)",
    min_value=0.001,
    value=1000.0
)

nu = mu / rho

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def plot_velocity(x, y, U, title, xlabel, ylabel):

    fig = go.Figure(
        data=go.Contour(
            x=x,
            y=y,
            z=U,
            colorscale="Viridis",
            colorbar=dict(title="Velocity (m/s)"),
            contours=dict(showlabels=True)
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        height=550
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_surface(x, y, U, title, xlabel, ylabel):

    X, Y = np.meshgrid(x, y)

    fig = go.Figure(
        data=go.Surface(
            x=X,
            y=Y,
            z=U,
            colorscale="Viridis",
            colorbar=dict(title="Velocity (m/s)")
        )
    )

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            zaxis_title="Velocity (m/s)"
        ),
        height=650
    )

    st.plotly_chart(fig, use_container_width=True)


def plot_profile(y, u, title, xlabel, ylabel="Velocity (m/s)"):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=y,
            y=u,
            mode="lines",
            line=dict(width=3),
            name="Analytical solution"
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 1. PLANE POISEUILLE FLOW
# =========================================================

if flow == "Plane Poiseuille Flow":

    st.header("Plane Poiseuille Flow")

    h = st.sidebar.number_input(
        "Half channel height h (m)",
        min_value=0.001,
        value=0.01
    )

    G = st.sidebar.number_input(
        "Pressure gradient parameter G (Pa/m)",
        min_value=0.001,
        value=1000.0
    )

    y = np.linspace(-h, h, 120)
    x = np.linspace(0, 1, 100)

    u = G/(2*mu)*(h**2-y**2)

    U = np.tile(u, (len(x), 1)).T

    plot_velocity(
        x, y, U,
        "Plane Poiseuille Velocity Contours",
        "Streamwise coordinate x (m)",
        "Transverse coordinate y (m)"
    )

    plot_surface(
        x, y, U,
        "Plane Poiseuille 3D Velocity Surface",
        "x (m)", "y (m)"
    )

    plot_profile(
        y, u,
        "Plane Poiseuille Velocity Profile",
        "y (m)"
    )

    st.metric(
        "Maximum velocity",
        f"{G*h**2/(2*mu):.5f} m/s"
    )


# =========================================================
# 2. COUETTE FLOW
# =========================================================

elif flow == "Couette Flow":

    st.header("Couette Flow")

    h = st.sidebar.number_input(
        "Channel height h (m)",
        min_value=0.001,
        value=0.01
    )

    U0 = st.sidebar.number_input(
        "Bottom plate velocity U0 (m/s)",
        value=0.0
    )

    U1 = st.sidebar.number_input(
        "Top plate velocity U1 (m/s)",
        value=1.0
    )

    y = np.linspace(0, h, 120)
    x = np.linspace(0, 1, 100)

    u = U0 + (U1-U0)*y/h

    U = np.tile(u, (len(x), 1)).T

    plot_velocity(
        x, y, U,
        "Couette Flow Velocity Contours",
        "x (m)", "y (m)"
    )

    plot_surface(
        x, y, U,
        "Couette Flow 3D Velocity Surface",
        "x (m)", "y (m)"
    )

    plot_profile(
        y, u,
        "Couette Flow Velocity Profile",
        "y (m)"
    )

    st.metric(
        "Average velocity",
        f"{(U0+U1)/2:.5f} m/s"
    )


# =========================================================
# 3. HAGEN-POISEUILLE FLOW
# =========================================================

elif flow == "Hagen-Poiseuille Flow":

    st.header("Hagen-Poiseuille Pipe Flow")

    R = st.sidebar.number_input(
        "Pipe radius R (m)",
        min_value=0.001,
        value=0.01
    )

    G = st.sidebar.number_input(
        "Pressure gradient parameter G (Pa/m)",
        min_value=0.001,
        value=1000.0
    )

    x = np.linspace(-R, R, 120)
    y = np.linspace(-R, R, 120)

    XX, YY = np.meshgrid(x, y)

    r = np.sqrt(XX**2 + YY**2)

    U = G/(4*mu)*(R**2-r**2)

    U[r > R] = np.nan

    plot_velocity(
        x, y, U,
        "Hagen-Poiseuille Pipe Cross-section",
        "x (m)", "y (m)"
    )

    fig = go.Figure(
        data=go.Surface(
            x=XX,
            y=YY,
            z=U,
            colorscale="Viridis"
        )
    )

    fig.update_layout(
        title="Hagen-Poiseuille 3D Velocity Distribution",
        scene=dict(
            xaxis_title="x (m)",
            yaxis_title="y (m)",
            zaxis_title="u (m/s)"
        ),
        height=650
    )

    st.plotly_chart(fig, use_container_width=True)

    r_line = np.linspace(0, R, 120)

    u_line = G/(4*mu)*(R**2-r_line**2)

    plot_profile(
        r_line, u_line,
        "Radial Velocity Profile",
        "Radial coordinate r (m)"
    )

    st.metric(
        "Maximum centreline velocity",
        f"{G*R**2/(4*mu):.5f} m/s"
    )


# =========================================================
# 4. STOKES FIRST PROBLEM
# =========================================================

elif flow == "Stokes First Problem":

    st.header("Stokes First Problem")

    U0 = st.sidebar.number_input(
        "Plate velocity U (m/s)",
        min_value=0.001,
        value=1.0
    )

    t = st.sidebar.number_input(
        "Time t (s)",
        min_value=0.000001,
        value=0.1,
        format="%.6f"
    )

    delta = 2*np.sqrt(nu*t)

    y_max = 6*delta

    y = np.linspace(0, y_max, 150)
    x = np.linspace(0, 1, 100)

    u = U0*erfc(y/(2*np.sqrt(nu*t)))

    U = np.tile(u, (len(x), 1)).T

    plot_velocity(
        x, y, U,
        "Stokes First Problem: Velocity Contours",
        "x (m)", "y (m)"
    )

    plot_surface(
        x, y, U,
        "Stokes First Problem: 3D Velocity Surface",
        "x (m)", "y (m)"
    )

    plot_profile(
        y, u,
        "Unsteady Velocity Profile",
        "Distance from plate y (m)"
    )

    st.metric(
        "Plate velocity",
        f"{U0:.5f} m/s"
    )

    st.metric(
        "Kinematic viscosity",
        f"{nu:.6e} m²/s"
    )

    st.metric(
        "Characteristic diffusion length 2√(νt)",
        f"{delta:.6e} m"
    )


# =========================================================
# 5. COUETTE-POISEUILLE FLOW
# =========================================================

elif flow == "Couette-Poiseuille Flow":

    st.header("Couette-Poiseuille Flow")

    h = st.sidebar.number_input(
        "Channel height h (m)",
        min_value=0.001,
        value=0.01
    )

    U0 = st.sidebar.number_input(
        "Bottom plate velocity U0 (m/s)",
        value=0.0
    )

    U1 = st.sidebar.number_input(
        "Top plate velocity U1 (m/s)",
        value=1.0
    )

    G = st.sidebar.number_input(
        "Pressure gradient parameter G (Pa/m)",
        value=1000.0
    )

    y = np.linspace(0, h, 150)
    x = np.linspace(0, 1, 100)

    u_couette = U0+(U1-U0)*y/h

    u_poiseuille = G/(2*mu)*y*(h-y)

    u = u_couette + u_poiseuille

    U = np.tile(u, (len(x), 1)).T

    plot_velocity(
        x, y, U,
        "Couette-Poiseuille Velocity Contours",
        "x (m)", "y (m)"
    )

    plot_surface(
        x, y, U,
        "Couette-Poiseuille 3D Velocity Surface",
        "x (m)", "y (m)"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=y, y=u_couette,
            mode="lines",
            name="Couette contribution"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=y, y=u_poiseuille,
            mode="lines",
            name="Poiseuille contribution"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=y, y=u,
            mode="lines",
            name="Combined velocity",
            line=dict(width=3)
        )
    )

    fig.update_layout(
        title="Superposition of Couette and Poiseuille Flow",
        xaxis_title="y (m)",
        yaxis_title="Velocity (m/s)",
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    st.metric(
        "Maximum velocity",
        f"{np.max(u):.5f} m/s"
    )


# =========================================================
# 6. RECTANGULAR DUCT FLOW
# =========================================================

elif flow == "Rectangular Duct Flow":

    st.header("Rectangular Duct Flow")

    alpha = st.sidebar.slider(
        "Aspect ratio a/b",
        min_value=0.1,
        max_value=10.0,
        value=1.0
    )

    b = st.sidebar.number_input(
        "Half-height b (m)",
        min_value=0.001,
        value=0.01
    )

    G = st.sidebar.number_input(
        "Pressure gradient parameter G (Pa/m)",
        min_value=0.001,
        value=1000.0
    )

    N = st.sidebar.slider(
        "Number of odd Fourier modes",
        min_value=5,
        max_value=50,
        value=20,
        step=5
    )

    X = np.linspace(-1, 1, 101)
    Y = np.linspace(-1, 1, 101)

    XX, YY = np.meshgrid(X, Y)

    W = np.zeros_like(XX)

    modes = np.arange(1, 2*N, 2)

    for m in modes:
        for n in modes:

            sign = (-1)**(
                (m-1)//2+(n-1)//2
            )

            coefficient = (
                16*sign/(m*n*np.pi**2)
            )

            eigenvalue = (
                (m*np.pi/(2*alpha))**2
                +(n*np.pi/2)**2
            )

            W += (
                coefficient/eigenvalue
                *np.cos(m*np.pi*XX/2)
                *np.cos(n*np.pi*YY/2)
            )

    w = G*b**2*W

    plot_velocity(
        X, Y, w,
        "Rectangular Duct Velocity Contours",
        "X = x/a", "Y = y/b"
    )

    plot_surface(
        X, Y, w,
        "Rectangular Duct 3D Velocity Surface",
        "X = x/a", "Y = y/b"
    )

    ix = np.argmin(abs(X))
    iy = np.argmin(abs(Y))

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=X, y=w[iy, :],
            mode="lines",
            name="Y = 0: Along X"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=Y, y=w[:, ix],
            mode="lines",
            name="X = 0: Along Y"
        )
    )

    fig.update_layout(
        title="Rectangular Duct Centreline Profiles",
        xaxis_title="Dimensionless coordinate",
        yaxis_title="Velocity (m/s)",
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    st.metric(
        "Maximum velocity",
        f"{np.max(w):.6f} m/s"
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Fluid Flow Visualization Lab | "
    "Analytical solutions for incompressible Newtonian flows"
)
