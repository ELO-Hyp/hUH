import numpy as np
import copy
import matplotlib.pyplot as plt

import src.deh as deh
import src.minibatching as mb



class SA_Aggregation():
    def __init__(self, available_nodes, available_spectra, n_endmembers, part_level=1,
                cutoff=0.1, p=2):
        self.av_nodes = available_nodes 
        # check sizes
        for n in self.av_nodes:
            try:
                if self.av_nodes[n].shape==self.shape:
                    pass
                else:
                    return "inconsistent sizes"
            except AttributeError:
                self.shape = self.av_nodes[n].shape
        
        self.av_spectra = available_spectra
        self.av_spectra_norm = np.array([
            n / np.sqrt(np.sum(n**2)) for n in self.av_spectra
        ])
        self.n = n_endmembers
        self.pl = part_level
        self.node_dict = {n:[np.random.randint(self.n) for i in range(self.pl)] for n in self.av_nodes}
        self.spectra = np.array([np.random.randint(len(self.av_spectra)) for i in range(self.n)])
        self.T = 1
        self.cutoff = cutoff
        self.power = p
        self.c = lambda x: new_cut_off(x, cut=self.cutoff, p=self.power)
        self.norm = True
        self.both = True
        
        
    def plot_spectra(self):
        for s in self.spectra:
            plt.plot(self.av_spectra[s])
        
        
    def aggregate_nodes(self):
        em_nodes = np.zeros((self.n, self.shape[0]))
        for n in self.node_dict:
            for i in self.node_dict[n]:
                em_nodes[i] += self.av_nodes[n]/self.pl
        self._maps = em_nodes
        return em_nodes
        
    
    def maps(self):
        try:
            return self._maps
        except AttributeError:
            self._maps = self.aggregate_nodes()
            return self._maps
        
        
    def update_single_spectra(self, data, nodei):
        "Always L1 error for updating spectra"
        rlist = list(range(self.n))
        rlist.pop(nodei)
        err_sans_i = data-self.maps()[rlist].T@self.av_spectra[self.spectra[rlist]]
        err_w_i = np.array([np.mean(np.abs(err_sans_i.astype(np.float128) - \
                                      np.outer(self.maps()[nodei],self.av_spectra[k]).astype(np.float128)))\
                        for k in range(len(self.av_spectra))])
        self.spectra[nodei] = np.argmin(err_w_i)
        return err_w_i.min()
    
    
    def update_single_spectra_L2(self, data, nodei):
        rlist = list(range(self.n))
        rlist.pop(nodei)
        ls1 = list(self.spectra)
        ls1.pop(nodei)
        l_spec = [k for k in range(len(self.av_spectra)) if k not in ls1]
        oerr = data-self.maps().T@self.av_spectra[self.spectra]
        #print(np.mean(oerr**2))
        err_sans_i = data-self.maps()[rlist].T@self.av_spectra[self.spectra[rlist]]
        werr = np.multiply(err_sans_i.T, self.maps()[nodei]).sum(axis=1)
        nisum = np.sum(self.maps()[nodei]**2)
        #print(werr.shape)
        err_w_i = np.array([werr@(self.av_spectra[self.spectra[nodei]]-self.av_spectra[k]) \
                            - nisum*np.sum(self.av_spectra[self.spectra[nodei]]**2)/2
                            + nisum*np.sum(self.av_spectra[k]**2)/2
                            for k in l_spec])
        #print(err_w_i.shape)
        self.spectra[nodei] = l_spec[np.argmin(err_w_i)]
        err = data-self.maps().T@self.av_spectra[self.spectra]
        #print(err.shape)
        return np.mean(err**2)-np.mean(oerr**2)
    
    
    def update_spectra_list(self, data, nodelist):
        for n in nodelist:
            self.score = self.update_single_spectra(data, n)
            
            
    def propose_update(self, data):
        '''
        Running with L2
        ''' 
        to_switch = np.random.choice(list(self.node_dict))
        pid =  np.random.randint(self.pl)
        o_num = self.node_dict[to_switch][pid]
        possible = list(range(self.n))
        possible.remove(o_num)
        new_num = np.random.choice(possible)
        self.node_dict[to_switch][pid]=new_num
        self._maps = self.aggregate_nodes()
        possible.remove(new_num)
        self.update_single_spectra_L2(data, o_num)
        self.update_single_spectra_L2(data, new_num)
        #print("changing ", to_switch, pid, "from", o_num, "to", new_num)
        change = True
        while change:
            no_change = True
            for p in range(self.n):
                check = self.update_single_spectra_L2(data, p)
                if check < 0:
                    no_change=False
            change = not no_change
            
            
    def calibrate_L1s(self, data):
        mean_spectrum = data.mean(axis=0)
        mean_L1 = np.mean(np.abs(data-mean_spectrum))
        self.L1_cal = mean_L1
        
        data_norm = (data.T/np.sqrt(np.sum(data**2, axis=-1))).T
        mean_N_spectrum = data_norm.mean(axis=0)
        mean_N_L1 = np.mean(np.abs(data_norm-mean_N_spectrum))
        self.L1_N_cal = mean_N_L1
        
        
    def L1B(self, data):

        data_norm = (data.T/np.sqrt(np.sum(data**2, axis=-1))).T
        recon = self.maps().T@self.av_spectra[self.spectra]
        recon_norm = (recon.T/np.sqrt(np.sum(recon**2, axis=-1))).T
        L1N_score = np.mean(np.abs(data_norm - recon_norm))
        #score = np.mean(np.abs(data_norm-self.maps().T@self.av_spectra_norm[self.spectra]))

        L1_score = np.mean(np.abs(data-recon))
        
        score = L1N_score/self.L1_N_cal + L1_score/self.L1_cal
        
        try:
            if self.best_L1 > score:
                self.best_L1 = score
        except AttributeError:
            self.best_L1 = score
        return score
        
            
            
    def L1(self, data):
        if self.norm:
            data_norm = (data.T/np.sqrt(np.sum(data**2, axis=-1))).T
            recon = self.maps().T@self.av_spectra[self.spectra]
            recon_norm = (recon.T/np.sqrt(np.sum(recon**2, axis=-1))).T
            score = np.mean(np.abs(data_norm - recon_norm))
            #score = np.mean(np.abs(data_norm-self.maps().T@self.av_spectra_norm[self.spectra]))
        else:
            score = np.mean(np.abs(data-self.maps().T@self.av_spectra[self.spectra]))
        try:
            if self.best_L1 > score:
                self.best_L1 = score
        except AttributeError:
            self.best_L1 = score
        return score
        
        
    def L2(self, data):
        return np.sqrt(np.mean((data-self.maps().T@self.av_spectra[self.spectra])**2))
    
    
    def coh(self, data):
        max_dot = 0
        sdots = []
        for i in self.spectra:
            si = self.av_spectra[i]# - self.av_spectra[i].mean()
            sdots.append(np.dot(si, si))
        for i in range(len(self.spectra)):
            x = self.spectra[i]
            avx = self.av_spectra[x]#-self.av_spectra[x].mean()
            for j in range(i+1,len(self.spectra)):
                y = self.spectra[j]
                avy = self.av_spectra[y]#-self.av_spectra[y].mean()
                mydot = np.dot(avx,avy)
                mydot /= np.sqrt(sdots[i]*sdots[j])
                max_dot = np.maximum(max_dot, mydot)
                #print(max_dot, mydot, i, j)
        return max_dot
    
    
    def L1_coh(self, data):
        max_dot = 0
        sdots = []
        #for i in self.spectra:
        #    sdots.append(np.dot(self.av_spectra[i],self.av_spectra[i]))
        for i in range(len(self.spectra)):
            x = self.spectra[i]
            for j in range(i+1,len(self.spectra)):
                y = self.spectra[j]
                mydot = np.abs(self.av_spectra[x]-self.av_spectra[y])
                mydot = np.sum(mydot)
                mydot = 1 - mydot/self.max_d
                max_dot = np.maximum(max_dot, mydot)
                #print(max_dot, mydot, i, j)
        return max_dot
    
    
    def L1_cohN(self, data):
        max_dot = 0
        sdots = []
        #for i in self.spectra:
        #    sdots.append(np.dot(self.av_spectra[i],self.av_spectra[i]))
        for i in range(len(self.spectra)):
            x = self.spectra[i]
            avsx = self.av_spectra[x]/np.sqrt(np.sum(self.av_spectra[x]**2))
            for j in range(i+1,len(self.spectra)):
                y = self.spectra[j]
                avsy = self.av_spectra[y]/np.sqrt(np.sum(self.av_spectra[y]**2))
                mydot = np.abs(avsy-avsx)
                mydot = np.sum(mydot)
                mydot = 1 - mydot/self.max_dn
                max_dot = np.maximum(max_dot, mydot)
                #print(max_dot, mydot, i, j)
        return max_dot
    
    
    def ccc(self, data):
        L1 = self.L1(data)
        L1cN = self.L1_cohN(data)
        L1c = self.L1_coh(data)
        return self.c(L1/self.best_L1)*np.maximum(L1c,L1cN)
        
    
    def dcc(self, data):
        L1 = self.L1(data)
        coh = self.coh(data)
        L1c = self.L1_coh(data)
        return self.c(L1/self.best_L1)*coh*L1c
    
    
    def L1_coh_cut(self, data):
        L1 = self.L1(data)
        coh = self.L1_coh(data)
        return self.c(L1/self.best_L1)*coh
    
    
    def set_max_d(self):
        dists = [[np.sum(np.abs(self.av_spectra[i]-self.av_spectra[j])) \
                  for i in range(len(self.av_spectra))]\
                  for j in range(len(self.av_spectra))]
        self.max_d = np.max(np.array(dists))
        
        
    def set_max_dn(self):
        dists = [[np.sum(np.abs(self.av_spectra[i]/np.sqrt(np.sum(self.av_spectra[i]**2))\
                                -self.av_spectra[j]/np.sqrt(np.sum(self.av_spectra[j]**2)))) \
                  for i in range(len(self.av_spectra))]\
                  for j in range(len(self.av_spectra))]
        self.max_dn = np.max(np.array(dists))
    
    
    def coh_cut(self, data):
        L1 = self.L1(data)
        coh = self.coh(data)
        return new_cut_off(L1/self.best_L1)*coh
    
    def cccb(self, data):
        L1 = self.L1B(data)
        L1cN = self.L1_cohN(data)
        L1c = self.L1_coh(data)
        return self.c(L1/self.best_L1)*np.maximum(L1c,L1cN)
        
        
    def set_obj(self, obj):
        if obj=='L2':
            self.obj = lambda x: self.L2(x)
        elif obj=='L1':
            self.obj = lambda x: self.L1(x)
        elif obj=='L1b':
            #needs to be calibrated first
            self.obj = lambda x: self.L1B(x)
        elif obj=='coh':
            self.obj = lambda x: self.coh(x)
        elif obj=='cc':
            self.obj = lambda x: self.coh_cut(x)
        elif obj=='lcoh':
            self.set_max_d()
            self.obj = lambda x: self.L1_coh(x)
        elif obj=='lcc':
            self.set_max_d()
            self.obj = lambda x: self.L1_coh_cut(x)
        elif obj=='dcc':
            self.set_max_d()
            self.obj = lambda x: self.dcc(x)
        elif obj=='ccc':
            self.set_max_d()
            self.set_max_dn()
            self.obj = lambda x: self.ccc(x)
        elif obj=='cccb':
            #needs to be calibrated first
            self.set_max_d()
            self.set_max_dn()
            self.obj = lambda x: self.cccb(x)
        
    def single_update(self, data):
        old_nodes = copy.deepcopy(self.node_dict)
        old_spectra = copy.deepcopy(self.spectra)
        old_obj = self.obj(data)
        self.propose_update(data)
        new_obj = self.obj(data)
        dE = new_obj-old_obj
        r = np.random.rand()
        reject = np.log(r) > -dE/self.T
        #print(np.log(r), -dE/self.T, new_obj, old_obj)
        if reject:
            self.node_dict = old_nodes
            self.spectra = old_spectra
            self._maps = self.aggregate_nodes()
            #print('rejected')
            return 0
        else:
            #print('accepted')
            return 1
        
        
    def descent(self, descent_rate, max_unchanged, data):
        n_unchanged = 0
        while n_unchanged < max_unchanged:
            change = self.single_update(data)
            if change == 0:
                n_unchanged += 1
            else:
                print(self.obj(data), "nuc", n_unchanged, self.T)
                n_unchanged = 0
            self.T /= descent_rate
                
                
def new_cut_off(x, cut = 0.1, p = 2):
    if x < 1+cut:
        return cut*((x-1)**p)/(cut**p) + 1
    else:
        return x
    
