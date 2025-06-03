import numpy as np
from sklearn.metrics import pairwise_kernels
from sklearn.metrics.pairwise import laplacian_kernel
import scipy.stats as stats
from scipy.spatial.distance import cdist


def RationalQuadraticKernel(x, y=None, c=1.0):
    y = x if y is None else y 
    dists = cdist(x, y, 'euclidean') 
    sq_dists = dists * dists 
    K = 1 - sq_dists/(sq_dists + c)
    return K 


def xcentering(k):
    # k is a n*n kernel matrix
    n = k.shape[0]
    
    if n % 2 != 0:
        raise ValueError("The input matrix must have an even number of rows and columns.")
    
    zeros = np.zeros(n // 2)
    ones = np.ones(n // 2)
    
    l = np.concatenate((zeros, ones)).reshape(-1, 1)
    u = np.concatenate((ones, zeros)).reshape(-1, 1)
    
    # define upper half centring
    hu = np.eye(n) - 1/(n/2) * np.dot(u, u.T)
    
    # define lower half centring
    hl = np.eye(n) - 1/(n/2) * np.dot(l, l.T)
    
    kc = np.dot(np.dot(hu, k), hl)
    return kc


def get_xhsic(Kt, Lt):
    # X = np.array([3, 1, 9, 3, 2, 1]).reshape(-1,1)
    # Y = np.array([1, 3, 2, 8, 2, 5]).reshape(-1,1)
    # compute their kernel matrices
    
    # hadamard product
    n = Kt.shape[0]//2
    hada = Kt * Lt
    xhsic = 1/(n**2)*np.sum(hada[:n, n:], axis=0).sum()
    return xhsic


def variance_xhsic(Kt, Lt, xhsic):
    n = Kt.shape[0] // 2
    term1 = 0
    for i in range(n):
        inner_sum = sum(Kt[i][j] * Lt[i][j] for j in range(n, 2*n))
        term1 += inner_sum ** 2
    variance = 1/n*(term1/n**2 - n * (xhsic**2))
    return variance


def xhsic_studentised(X, Y):
    n = len(X)//2
    K = pairwise_kernels(X, metric='rbf')
    L = pairwise_kernels(Y, metric='rbf')
    Kt = xcentering(K)
    Lt = xcentering(L)
    xhsic = get_xhsic(Kt, Lt)
    variance = variance_xhsic(Kt, Lt, xhsic)
    # xhsic_bar = np.sqrt(n) * xhsic / np.sqrt(variance)
    xhsic_bar = np.sqrt(n) * xhsic / np.sqrt(variance)

    return xhsic_bar


def xhsic_test(X, Y, alpha=0.05):
    xhsic_bar = xhsic_studentised(X, Y)
    # critical value
    c = stats.norm.ppf(1-alpha) 
    if xhsic_bar >= c:
        reject = 1
    else:
        reject = 0
    return reject


def xlancaster_test(X, Y, Z, alpha=0.05, kernel='rbf'):
    n = len(X)//2
    c = stats.norm.ppf(1-alpha) 
    if kernel == 'rbf':
        K = pairwise_kernels(X, metric='rbf')
        L = pairwise_kernels(Y, metric='rbf')
        M = pairwise_kernels(Z, metric='rbf')
    elif kernel == 'RQ':
        K = RationalQuadraticKernel(X)
        L = RationalQuadraticKernel(Y)
        M = RationalQuadraticKernel(Z)
    elif kernel == 'laplacian':
        K = laplacian_kernel(X, gamma=0.8)
        L = laplacian_kernel(Y, gamma=0.8)
        M = laplacian_kernel(Z, gamma=0.8)
    Kt = xcentering(K)
    Lt = xcentering(L)
    Mt = xcentering(M)
    
    reject = 0
    # XY|Z
    xhsic_XY_Z = get_xhsic(Kt*Lt, Mt)
    variance_XY_Z = variance_xhsic(Kt*Lt, Mt, xhsic_XY_Z)
    xhsic_XY_Z_bar = np.sqrt(n) * xhsic_XY_Z / np.sqrt(variance_XY_Z)
    if xhsic_XY_Z_bar >= c:
        # XZ|Y
        xhsic_XZ_Y = get_xhsic(Kt*Mt, Lt)
        variance_XZ_Y = variance_xhsic(Kt*Mt, Lt, xhsic_XZ_Y)
        xhsic_XZ_Y_bar = np.sqrt(n) * xhsic_XZ_Y / np.sqrt(variance_XZ_Y)
        if xhsic_XZ_Y_bar >= c:
            # YZ|X
            xhsic_YZ_X = get_xhsic(Lt*Mt, Kt)
            variance_YZ_X = variance_xhsic(Lt*Mt, Kt, xhsic_YZ_X)
            xhsic_YZ_X_bar = np.sqrt(n) * xhsic_YZ_X / np.sqrt(variance_YZ_X)
            if xhsic_YZ_X_bar >= c:
                reject = 1

    # reject the null hypothesis if all three statistics are greater than the critical value
    # let reject = 0 as soon as one of the statistics is less than the critical value
    # without computing the other statistics

    return reject

def offdiag_kernel(k):
    # for a 2nx2n matrix, get the submatrix of size nxn from the off-diagonal
    # get 1-n rows and n+1-2n columns
    n1 = k.shape[0] // 2
    return k[:n1, n1:]

def get_xdHSIC_d(K):
    n_var = len(K)
    n2 = K[0].shape[0]
    term1, term2, term3, term4 = 1, 1, 1, 1
    for k in K:
        term1 = term1 * k
        term2 = term2 * np.sum(k, axis=0)
        term3 = term3 * np.sum(k, axis=1)
        term4 = term4 * np.sum(k)
    term1 = np.sum(term1)
    term2 = np.sum(term2)
    term3 = np.sum(term3)
    term4 = np.sum(term4)
    xdhsic = term1/n2**2 - term2/n2**(n_var+1) - term3/n2**(n_var+1) + term4/n2**(2*n_var)
    return xdhsic


def variance_xdHSIC_d(K, xdhsic):
    n_var = len(K)
    n3 = K[0].shape[0]
    term1 = 1
    term2 = 1
    term3 = 1
    for k in K:
        term1 *= k
        term2 *= np.sum(k, axis=0)
        term3 *= np.sum(k, axis=1)
    
    term4 = np.sum(K[0], axis=1)
    for k in K[1:]:
        term4 *= np.sum(k)
    
    term1 = np.sum(term1, axis=1)
    term3 = np.transpose(term3)

    inner_vec = term1/n3 - term2/n3**n_var - term3/n3**n_var + term4/n3**(2 * n_var-1)
    inner_vec = inner_vec - xdhsic
    term = np.dot(inner_vec, inner_vec)
    # variance = term/(n3 * n3/n_var)  #d or (d-2)*2
    variance = term/(n3 * n3/(n_var-2)**2) 
    return variance

def get_studentised_xdHSIC_d(X):
    n = len(X[0])//2
    K = [pairwise_kernels(x, metric='rbf') for x in X]
    K = [offdiag_kernel(k) for k in K]
    xdhsic = get_xdHSIC_d(K)
    variance = variance_xdHSIC_d(K, xdhsic)

    studentised = np.sqrt(n) * xdhsic / np.sqrt(variance)
    return studentised

def xdHSIC_test_d(X, alpha=0.05):
    xdhsic_bar = get_studentised_xdHSIC_d(X)
    # critical value
    c = stats.norm.ppf(1-alpha) 
    if xdhsic_bar >= c:
        reject = 1
    else:
        reject = 0
    return reject

def xdHSIC_pvalue_d(X):
    xdhsic_bar = get_studentised_xdHSIC_d(X)
    p_value = 1 - stats.norm.cdf(xdhsic_bar)
    return p_value

from itertools import combinations

def hp(K):
    result = K[0]
    for i in range(1, len(K)):
        result *= K[i]
    return result

def factorisation_xSI_xLI(X, alpha=0.05):
    d = len(X)
    n = len(X[0])//2
    c = stats.norm.ppf(1-alpha)
    # define K as the numpy array (d, n, n) from the list of K
    K = [pairwise_kernels(X[i], metric='rbf') for i in range(d)]
    Kt = np.array([xcentering(K[j]) for j in range(d)])

    reject = 0

    items = list(range(1, d + 1))
    unique_splits = set()
    
    for r in range(1, d // 2+1):  # Avoid redundant groups
        for subset in combinations(items, r):
            b1 = frozenset(subset)
            b2 = frozenset(items) - b1
            unique_splits.add(frozenset([b1, b2]))
            b1 = np.array(list(b1)) - 1
            b2 = np.array(list(b2)) - 1
            xSI = get_xhsic(xcentering(hp(Kt[b1])), xcentering(hp(Kt[b2])))
            variance = variance_xhsic(xcentering(hp(Kt[b1])), xcentering(hp(Kt[b2])), xSI)
            studentised = np.sqrt(n) * xSI / np.sqrt(variance)
            # if studentised >= c, continue; else terminate and return 0. If all are rejected, return 1
            if studentised < c:
                return 0
    return 1