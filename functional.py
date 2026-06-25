import numpy as np 
import math
from scipy.special import gamma
from tqdm import tqdm
from itertools import product 

class Functional:

    def __init__(self, R, L, max_polynomial_order, data, f_data, make_VW=True):
        self.R = R
        self.L = L
        self.x = data
        self.f = f_data
        if len(data.shape)==1:
            self.n = 1
            self.f_mu = self.f_mu_1d
            self.phi_int = self.phi_int_1d
        else:
            self.n = data.shape[1]
            self.f_mu = self.f_mu_nd
            self.phi_int = self.phi_int_nd


        p_grid = generate_multi_indices(n=self.n, max_polynomial_order=max_polynomial_order)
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

        if make_VW:
            # calculate V_matrix which is necessary to calculate weighted L2 norm
            print("Create matrix V")
            matrix_V = np.empty((len(p_grid),len(p_grid)))
            with tqdm(total=len(p_grid)**2) as pbar:
                for i in range(0, len(p_grid)):
                    for j in range(0, len(p_grid)):
                        matrix_V[i,j] = self.V_element(p_grid[i]+p_grid[j])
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

    def f_mu_1d(self, p, x):
        l_elem_1 = self.L**(p[0]+1)/(p[0]+1) 
        l_elem_2 = self.L**(p[0]+2)/(p[0]+2)
        r_elem_1 = 2*self.R**(p[1]+1)/(p[1]+1) 
        r_elem_2 = 2*self.R**(p[1]+2)/(p[1]+2)
        r_elem_mix =  2*self.R**(p[0]+p[1]+3)\
            /(p[0]+p[1]+3)*(1/(p[0]+1)-1/(p[0]+2))
        if p[0] % 2 == 0:
            if p[1] % 2 == 0:
                output = l_elem_2*r_elem_1+x**(p[0]+2)*r_elem_mix
            else:
                output = l_elem_2*r_elem_1
        else:
            if p[1] % 2 == 0:
                output = l_elem_1*r_elem_2*x
            else:
                output = (l_elem_1*r_elem_2*x - x**(p[0]+2)*r_elem_mix)
        return output
    
        
    def f_mu_nd(self, alpha, x):
        beta = alpha[1:]
        integral = self.L**(alpha[0]+2)/(alpha[0]+2) * t1_calc(beta, self.R) \
            + self.L**(alpha[0]+1)/(alpha[0]+1) * t2_calc(beta, self.R, x) \
                    + (-1)**(alpha[0])/(alpha[0]+1)/(alpha[0]+2) * t3_calc(beta, self.R, x, alpha[0]+2)
        return integral

    def phi_int_1d(self, p):
        if np.any(p % 2 == 1):
            output = 0
        else:
            len(p)==2
            output = 2*self.L**(p[0]+1)/(p[0]+1) * \
                2*self.R**(p[1]+1)/(p[1]+1) 
     
        return output
    
    def phi_int_nd(self, p):
        if np.any(p % 2 == 1):
            output = 0
        else: 
            output = 2*self.L**(p[0]+1)/(p[0]+1) * t1_calc(p[1:], self.R)
        return output
    
    def V_element(self, p):
        output = self.phi_int(p)
        for i in range(0, len(p)):
            p_i = np.zeros(len(p))
            p_i[i] = 2*self.n+4
            output += self.phi_int(p+p_i)
        return output

    def W_element(self, p1, p2):
        output = 0
        ee = np.eye(len(p1))
        for i in range(0, len(p1)):
            if np.any(p1-ee[i,:]<0) or np.any(p2-ee[i,:]<0):
                output += 0
            else: 
                output += p1[i]*p2[i]*self.phi_int(p1+p2-2*ee[i,:]) 
        return output 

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
        with tqdm(total=len(self.p_grid)*len(x_vec)) as pbar:
            for i in range(0, len(self.p_grid)):
                for j in range(0, len(x_vec)):
                    f_mu_vals_ext[i,j] = self.f_mu(self.p_grid[i], x_vec[j])
                    pbar.update()
        f_res_ext = np.sum(f_mu_vals_ext * a[:,None], axis=0)
        return f_res_ext


def tuples_with_sum(n, k):
        if n == 1:
            yield (k,)
            return
        
        for i in range(k + 1):
            for rest in tuples_with_sum(n - 1, k - i):
                yield (i,) + rest


def multinomial_exact(n: int, ks) -> int:
    ks = np.asarray(ks, dtype=np.int64)
    if ks.sum() != n:
        raise ValueError("ks must sum to n")
    if np.any(ks < 0):
        raise ValueError("ks must be nonnegative")

    res = 1
    remaining = n
    for k in ks:
        res *= math.comb(remaining, int(k))
        remaining -= int(k)
    return res

def compositions(m, k):
    """All k-tuples of nonnegative ints summing to m."""
    if k == 1:
        yield (m,)
        return
    for i in range(m + 1):
        for tail in compositions(m - i, k - 1):
            yield (i,) + tail

def parity_tuples(n, k, odd_pos):
    """
    Generate all k-tuples summing to n with:
      - positions in odd_pos are odd
      - all other positions are even
    """
    odd_pos = set(odd_pos)
    base = [1 if i in odd_pos else 0 for i in range(k)]
    s = sum(base)
    rem = n - s

    # feasibility checks
    if rem < 0 or rem % 2 != 0:
        return  # no solutions

    m = rem // 2
    for b in compositions(m, k):
        yield tuple(base[i] + 2 * b[i] for i in range(k))

def t1_calc(beta, R):
    d = len(beta)
    modulo_beta = np.sum(beta)
    output = 2*R**(modulo_beta+d)/(modulo_beta+d)/gamma(modulo_beta/2+d/2)*np.prod(gamma(beta/2+1/2))
    if np.any(beta % 2 == 1):
        output = 0
    return output

def t2_calc(beta, R, a):
    d = len(beta)
    add_one = np.eye(d)
    exp_tuples = add_one+beta

    int_t2 = 0
    for k in range(0,len(exp_tuples)):
        int_t2 += a[k] * t1_calc(exp_tuples[k], R)
    return int_t2

def t3_calc(beta, R, a, alpha):

    d = len(beta)

    beta_odd_positions = np.where(beta % 2 == 1)[0]
    k_tuples = np.array(list(parity_tuples(alpha, d, odd_pos=beta_odd_positions)))

    int_t3 = 0

    for k in k_tuples:
        me = multinomial_exact(alpha, k)
        ma = np.prod(a ** k)
        int1 = t1_calc(k+beta, R)
        int_t3 += me*ma*int1
    # if int_t3 != 0:
    #     print(int_t3)
    return int_t3


def generate_multi_indices(n, max_polynomial_order):
    dim = n + 1
    result = []

    def build(current, remaining_sum, position):
        if position == dim:
            result.append(tuple(current))
            return
        
        # Limit current entry so total sum stays ≤ max_polynomial_order
        for i in range(remaining_sum + 1):
            current.append(i)
            build(current, remaining_sum - i, position + 1)
            current.pop()

    build([], max_polynomial_order, 0)
    return np.array(result, dtype=int)