import numpy as np 
import math
from scipy.special import gamma
from tqdm import tqdm
from itertools import product 

class Functional_eigenfunctions:

    def __init__(self, R, L, max_order, data, f_data):
        self.R = R
        self.L = L
        self.x = data
        self.f = f_data

        p_grid = generate_multi_indices(n=1, max_polynomial_order=max_order)
        self.p_grid = p_grid

        # calculate f_mu vals 
        print("Create matrix U")
        f_mu_vals = np.empty((len(p_grid), len(self.x)))
        with tqdm(total=len(p_grid)*len(self.x)) as pbar:
            for i in range(0, len(p_grid)):
                for j in range(0, len(self.x)):
                    f_mu_vals[i,j] = self.f_mu(p_grid[i], self.x[j])
                    pbar.update()
        self.f_mu_vals = f_mu_vals

        # calculate V_matrix which is necessary to calculate weighted L2 norm
        print("Create matrix V")
        matrix_V = np.empty((len(p_grid),len(p_grid)))
        with tqdm(total=len(p_grid)**2) as pbar:
            for i in range(0, len(p_grid)):
                for j in range(0, len(p_grid)):
                    matrix_V[i,j] = self.V_element(p_grid[i],p_grid[j])
                    pbar.update()
        self.matrix_V = matrix_V

        print("Create matrix W")
        matrix_W=np.empty((len(p_grid),len(p_grid)))
        with tqdm(total=len(p_grid)**2) as pbar:
            for i in range(0, len(p_grid)):
                for j in range(0, len(p_grid)):
                    matrix_W[i,j] = self.W_element(p_grid[i], p_grid[j])
                    pbar.update()
        self.matrix_W = matrix_W    

    def f_mu(self, p, x):
        m = p[0]
        n = p[1]
        if m > 0 and n > 0:
            output = expression(m, n, x, self.R, self.L)
        elif m > 0 and n == 0:
            output = expression_n0(m, x, self.R, self.L)
        elif m == 0 and n > 0:
            output = expression_m0(n, x, self.R, self.L)
        elif m == 0 and n== 0:
            output = expression_m0_n0(x, self.R, self.L)
        return output
    
    def V_element(self, p1, p2):

        I_m = I_cos(p1[0], p2[0], self.R)
        I_n = I_cos(p1[1], p2[1], self.L)

        J_m = J_cos6(p1[0], p2[0], self.R)
        J_n = J_cos6(p1[1], p2[1], self.L)

        return I_m * I_n + I_m * J_n + J_m * I_n
    

    def W_element(self, p1, p2):
        pi = np.pi
        L = self.L
        R = self.R

        m_1 = p1[0]
        m_2 = p2[0]

        n_1 = p1[1]
        n_2 = p2[1]

        term_t0 = (
            (n_1 * pi / (2 * L))
            * (n_2 * pi / (2 * L))
            * cos_cos_int(m_1, m_2, R)
            * sin_sin_int(n_1, n_2, L)
        )

        term_t1 = (
            (m_1 * pi / (2 * R))
            * (m_2 * pi / (2 * R))
            * sin_sin_int(m_1, m_2, R)
            * cos_cos_int(n_1, n_2, L)
        )

        return term_t0 + term_t1


    def mse(self, omega):
        return 1/len(self.x)*np.sum((self.f-self.f_mu_vals.T.dot(omega))**2)

    def norm_Lw2(self, a):
        return a @ self.matrix_V @ a

    def norm_grad_phi(self, a):
        return a @ self.matrix_W @ a
    
    def get_prediction(self, a):
        return np.sum(self.f_mu_vals * a[:,None], axis=0)
    
    def get_prediction_extrapolate(self, a, x_vec):
        f_mu_vals_ext = np.empty((len(self.p_grid), len(x_vec)))
        for i in range(0, len(self.p_grid)):
            for j in range(0, len(x_vec)):
                f_mu_vals_ext[i,j] = self.f_mu(self.p_grid[i], x_vec[j])
        f_res_ext = np.sum(f_mu_vals_ext * a[:,None], axis=0)
        return f_res_ext


def generate_multi_indices(n, max_polynomial_order):
    dim = n + 1
    
    # Generate all possible tuples where each entry is between 0 and max_polynomial_order
    all_tuples = product(range(max_polynomial_order + 1), repeat=dim)
    
    # Filter tuples whose sum is <= max_polynomial_order
    valid = [t for t in all_tuples if sum(t) <= max_polynomial_order]
    
    return np.array(valid, dtype=int)

def expression(m, n, x, R, L):
    term1 = (
        2 * np.sin(R * np.pi / 2 * (m / R + n * x / L))
        * np.cos((m - n) * np.pi / 2)
        / ((m / R + n * x / L) * np.pi)
    )
    term2 = (
        2* np.sin(R * np.pi / 2 * (m / R - n * x / L))
        * np.cos((m + n) * np.pi / 2)
        / ((m / R - n * x / L) * np.pi)
    )
    return - 1/(2*np.sqrt(R*L))* ((2*L)/(n*np.pi))**2*(term1 + term2)

def expression_m0(n, x, R, L):
    return 2/np.sqrt(2*R*L)*(2*L/(n*np.pi))**2*(R*np.cos(n*np.pi)-L/(n*np.pi*x)*(2*np.cos(n*np.pi/2)*np.sin(n*np.pi*R*x/(2*L))))

def expression_n0(m, x, R, L):
    return  1/np.sqrt(2*R*L) * (4*(-1)**m*L*R**2*x/(np.pi**2*m**2) + 4*(-1)**m*R**3*x**2/(np.pi**2*m**2) - 4*L*R**2*x/(np.pi**2*m**2) + 4*R**3*x**2/(np.pi**2*m**2))

def expression_m0_n0(x, R, L):
    return 1/np.sqrt(R*L)*( L**2*R + R**3*x**2/3)




def I_cos(a, b, S):
    if a == 0 and b == 0:
        return 2 * S
    elif a == b:
        return S
    else:
        return 0.0

def K6(k):
    """
    Integral from -1 to 1 of:
    u^6 * cos(k*pi*(u+1)/2) du
    """
    if k == 0:
        return 2 / 7

    if k % 2 != 0:
        return 0.0

    c = k * np.pi / 2
    return 12 / c**2 - 240 / c**4 + 1440 / c**6


def J_cos6(a, b, S):
    return S**7 * 0.5 * (K6(a - b) + K6(a + b))

def cos_cos_int(a, b, S):
    if a == 0 and b == 0:
        return 2 * S
    elif a == b:
        return S
    else:
        return 0.0

def sin_sin_int(a, b, S):
    if a == b and a != 0:
        return S
    else:
        return 0.0

