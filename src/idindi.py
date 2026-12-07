def all_ndi(spectrum):
    L = len(spectrum)
    ndis = np.zeros((L,L),dtype=np.float64)
    for i in range(L-1):
        for j in range(i+1,L):
            ndis[i,j] = (spectrum[i]-spectrum[j])/(spectrum[j]+spectrum[i]+1e-6)
    return ndis

def lum_ndi(spectrum1, spectrum2):
    L = len(spectrum1)
    lndi = []
    for i in range(L):
        lndi.append(np.abs((spectrum1[i]-spectrum2[i])/(spectrum1[i]+spectrum2[i]+1e-6)))
    return np.array(lndi)

def indindi(spectrum1, spectrum2):
    L = len(spectrum1)
    ndis1 = all_ndi(spectrum1)
    ndis2 = all_ndi(spectrum2)
    lndi = lum_ndi(spectrum1, spectrum2)
    ndi_sum = np.sum(np.abs(ndis1-ndis2))
    m_normed = (2*lndi.sum() + ndi_sum)/(L*L)
    return m_normed