"""
Code to allow minibatching with binary linear unmixing tactile hierarchies (BLUTHS)

J.L.Garrett 2026
license in folder
"""

import numpy as np
import copy
import src.deh as deh



class Sample():
    def __init__(self, data, split_var, weights):
        self.data = data
        self.split_var=split_var
        self.weights=weights
    
    def __len__(self):
        return len(self.data)


def mb_AA_step(DEH, data, n_update_points, split_var=(), levels=(), node=()):
    if len(split_var)==0:
            split_var = data
            
    if len(node)==0:
        nodes = list(DEH.nodes.keys())
    else:
        nodes = node
       
    nodes_all = list(DEH.nodes.keys())
    depth = DEH.get_depth()
    if len(levels)==0:
        levels = np.arange(depth, -1, -1)
    else:
        levels = np.sort(levels)[::-1]
        
    for level in levels:
        for n in nodes:
            if len(n)==level:                         
                #update_pix = np.random.choice(len(data),
                #                              n_update_points)


                #DEH.subsamp = update_pix
                mb_single_node_AA_update(DEH, data,
                                         n, split_var=split_var)
                #DEH.subsamp = []

                
def mb_single_node_AA_update(DEH, data,node,split_var=()):
    if len(split_var)==0:
        split_var = data
    S = DEH.simple_predict(split_var)
    rel_pix = DEH.nodes[node].map > 0
    
    if rel_pix.sum()==0:#DEH.nodes[node].map.sum()==0:
        return -1 
    eL = DEH.remainder_at_level(data, len(node))
    elo_sum = np.sum(np.multiply((DEH.weights[rel_pix]*DEH.nodes[node].map[rel_pix].astype(np.float64)).T,
                                 eL[rel_pix].T), axis=1)
    denom_2_sum = DEH.weights[rel_pix] * DEH.nodes[node].map[rel_pix].astype(np.float64)**2
    denom = np.sum(denom_2_sum)
    
    lc = DEH.nodes[node].classifier
    rem = data[rel_pix] - lc
    elo = elo_sum@rem.T
    norm = np.array([i@i for i in rem]) + 1e-16
    
    #only AA available
    if DEH.aa:
        DEH_int = np.array([DEH.weights[rel_pix][i]*DEH.nodes[node].map[rel_pix][i]*rem[i]@eL[rel_pix][i] for i in range(len(rem))])
        DEH_int_denom = np.array([DEH.weights[rel_pix][i] * DEH.nodes[node].map[rel_pix][i]**2 for i in range(len(rem))])
        a = (elo - DEH_int)/((denom - DEH_int_denom + 1e-16)*norm)#np.sum(elo-np.diag(eld), axis=1)/(denom*norm)
        a[a>1]=1
        a[a<0]=0
    else:
        a = np.ones_like(norm, dtype=np.float32)
    total_change = np.zeros_like(a)
    total_change[a>0] = - (denom*norm[a>0])/2*a[a>0]**2 + elo[a>0].T*a[a>0].T
    best_sig2 = np.argmax(total_change)
    
    if total_change[best_sig2] < 0:
        if DEH.aa:
            return -1
    
    try:
        top_sum = a[best_sig2]
    except IndexError:
        return -1
    beta = top_sum
    beta = np.minimum(np.maximum(beta,0),1)
    try:
        nspec = data[rel_pix][best_sig2]
    except IndexError:
        pass

    classifier_r_new = (1-beta)*DEH.nodes[node].classifier + beta*nspec#+ beta*rem[best_sig2]
    DEH.nodes[node].classifier = classifier_r_new
    #if np.sum(classifier_r_new**2)>1:
    #    print(node, np.sum(classifier_r_new**2), beta)
                

def mb_node_grad_step(DEH, data, n_update_points, split_var=(), levels=(), node=()):
    '''
    Iterate over nodes to update in node grad step, with minibatchin enabled
    '''
    if len(split_var)==0:
            split_var = data
            
    if len(node)==0:
        nodes = list(DEH.nodes.keys())
    else:
        nodes = node
       
    nodes_all = list(DEH.nodes.keys())
    depth = DEH.get_depth()
    if len(levels)==0:
        levels = np.arange(depth-1, -1, -1)
    else:
        levels = np.sort(levels)[::-1]
        
    for level in levels:
        for n in nodes:
            if len(n)==level:
                #print('node', n)
                if n+'1' in nodes_all:
                    DEH.nodes[n].splitter = (DEH.shrink* DEH.nodes[n].splitter[0],
                                             DEH.shrink* DEH.nodes[n].splitter[1])
                    DEH.nodes[n].h_update = 0 
                    DEH.nodes[n].W_update = np.zeros(data.shape[-1],
                                              dtype=np.float32)
                        
                            
                    #update_pix = np.random.choice(len(data),
                    #                              n_update_points)

                    #print('W')
                    #DEH.subsamp = update_pix
                    DEH.node_grad(n, data, scaling_factor=DEH.scaling_factor,
                                  var='W',
                                      split_var=split_var,
                                      only_ends=DEH.only_ends)
                    
                    #print('h')
                    #update_pix = np.random.choice(len(data),
                    #                              n_update_points)
                    #DEH.subsamp = update_pix
                    DEH.node_grad(n, data, scaling_factor=DEH.scaling_factor,
                                  var='h',
                                      split_var=split_var,
                                      only_ends=DEH.only_ends)
                    #DEH.subsamp = []
        
    
def mb_quick_alt(DEH, data, n_update_points, split_var=(), levels=(), node=(),
                spect=True, spat=True):
    update_pix = np.random.choice(len(data), n_update_points)
    DEH.subsamp = update_pix
    #print("aastep")
    in_data = DEH.load_data(data,update_pix)
    spl_data = DEH.load_split(split_var,update_pix)
    if spect:
        mb_AA_step(DEH, in_data, n_update_points=n_update_points, split_var=spl_data,
              levels=levels, node=node)
    #print("ngstep")
    if spat:
        mb_node_grad_step(DEH, in_data, n_update_points=n_update_points, split_var=spl_data,
              levels=levels, node=node)
    
    DEH.subsamp = []
    

def mb_equiliberate(DEH, data, n_update_points, n_runs = 10, split_var=(),
                    sample_cube = (), node=(), spect=True, spat=True):
    depth = DEH.get_depth()
    def evaluate():
        S=DEH.simple_predict(sample_cube.split_var)
        obj = 0
        av_max = np.min(np.max(S, axis=1))
        #print(av_max)
        lrec= []
        for i in range(1,depth+1):
            eL = DEH.remainder_at_level(sample_cube.data, i)
            lobj = (np.sum((eL.T**2), axis=0)*sample_cube.weights).mean()
            obj += (DEH.scaling_factor**i)*lobj
            #print(lobj)

            lrec.append(lobj)
        lrec.append(obj)
        return lrec
    
    objs = []
    for i in range(n_runs):
        mb_quick_alt(DEH, data, n_update_points, split_var=split_var, node=node,
                    spect=spect, spat=spat)
        if len(sample_cube)>0:
            objs.append(evaluate())
    return objs
    
    
def mb_grow_all(DEH, data, npts, nruns, split_var, max_endnodes, sample,
               data_func = lambda x,y: x[y], split_func = lambda x,y: x[y],
               certain_growth=False, set_scale=-1, split_min=10):
    #initialize first 2-split
    
    DEH.load_data = data_func
    DEH.load_split = split_func
    
    DEH.nodes_per_cycle = []
    DEH.neighbors = np.ones(data.shape[0])
    DEH.full_weights = np.ones(data.shape[0])
    #DEH.neighbors = np.zeros(data.shape[0])#deh.quick_nn(data.reshape(DEH.plot_size + (-1,)), k_size=1).flatten()
    #DEH.set_neighbor_weights(data, ())
    data = data
            
    DEH.get_full_weights()
    split_var = split_var
    
    DEH.get_full_weights()
    
    DEH.weights = sample.weights
    DEH.parameter_initialization(sample.data)
    
    DEH.sparse_grow_node(sample.data, sample.split_var, '')
    if set_scale > 0:
        DEH.scaling_factor = (set_scale)**(1/DEH.get_depth())
    mb_equiliberate(DEH, data, npts, nruns,
                    split_var=split_var, sample_cube=sample)
    
    #if certain_growth:
    #    cg = 1
    DEH.shrink=1.0*(1-1/nruns)
    for Ln in range(1,DEH.get_depth()):
        nodes = [n for n in DEH.nodes if len(n) < Ln]
        mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample, node=nodes)

    DEH.shrink=1.0
    nu = mb_sparsifyII(DEH, data, npts, nruns, sample,
                     split_var=split_var, rate=4,
                     certain_growth=False, penalty='gamma')
    
    
    #delete nodes that fall below threshold
    mb_delete_small_nodes(DEH, sample.split_var, vmin=1)
    mb_clean_lower_levels(DEH)
    mb_substantiate_zeros(DEH)
    #print(DEH.nodes)

    cycle = 0
    DEH.nodes_per_cycle.append(list(DEH.nodes.keys()))
    
    #while cycle < n_cycles:
    while len(DEH.get_end_nodes()) < max_endnodes:
        cycle += 1
        print(cycle, 'cycle')
        
        
        
        #split each previous endnode
        en = DEH.get_base_endnodes()
        DEH.simple_predict(sample.split_var)
        DEH.binarize_lmdas()
        DEH.lmda_2_map()
        DEH.weights = sample.weights
        DEH.nu = 0
        
        if certain_growth:
            cg = len(DEH.get_end_nodes())
               
        for n in DEH.nodes:
            print(n,(DEH.nodes[n].map**2).sum())
        for n in en:
            print("node: ", n, (DEH.nodes[n].map >0.5).sum())
            if (DEH.nodes[n].map >0.5).sum() > split_min:
                DEH.sparse_grow_node(sample.data, sample.split_var, n)
                DEH.weights = sample.weights
                old_full_weight = DEH.full_weights
                DEH.full_weights = sample.weights
                DEH.init_node_split(n, sample.data, nruns, n_pts=-1, split_var=sample.split_var)
                DEH.full_weights = old_full_weight
        
        if set_scale > 0:
            DEH.scaling_factor = (set_scale)**(1/DEH.get_depth())
        
        #for k in range(2):
        DEH.nu = 0
        print("equilib")
        
        mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)

        #shake
        mb_shake(DEH, data, npts, nruns, sample=sample,
                        split_var=split_var, penalty='gamma')

        nu = mb_sparsifyII(DEH, data, npts, nruns, sample, split_var=split_var, rate=2,
                        certain_growth=0, threshold=0, penalty='gamma') # 2 originates from max k = 2

        #mb_sparsifyII(DEH, data, npts, nruns, sample, split_var=split_var, rate=2,
             #           certain_growth=cg+2, threshold=0) # 2 originates from max k = 2

        #delete nodes that fall below threshold
        #DEH.deh = DEH.copy()
        #mb_delete_small_nodes(DEH, sample.split_var, vmin=1)
        #mb_clean_lower_levels(DEH)
        #mb_substantiate_zeros(DEH)
        
        if set_scale > 0:
            DEH.scaling_factor = (set_scale)**(1/DEH.get_depth())
        
        DEH.shrink=1.0*(1-1/nruns)
        for Ln in range(1,DEH.get_depth()):
            print("desparsifying level", Ln)
            nodes = [n for n in DEH.nodes if len(n) == Ln]
            mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample, node=nodes)
        
        DEH.shrink=1.0
        mb_shake(DEH, data, npts, nruns, sample=sample,
                        split_var=split_var, penalty='gamma')
        
        
        DEH.deh = DEH.copy()
        mb_delete_small_nodes(DEH, sample.split_var, vmin=1)
        mb_clean_lower_levels(DEH)
        mb_substantiate_zeros(DEH)
        
        DEH.save(DEH.save_name + '_cycle_' + str(cycle) +'.h5')
        
        mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)
        
        
        nu = mb_sparsifyII(DEH, data, npts, nruns, sample, split_var=split_var, rate=2,
                        certain_growth=0, threshold=20, penalty='gamma')
        #mb_sparsifyII(DEH, data, npts, nruns, sample, split_var=split_var, rate=2,
        #                certain_growth=cg+1, threshold=20)
        
        #delete nodes that fall below threshold
        DEH.deh = DEH.copy()
        #DEH.save(DEH.save_name + '_cycle_' + str(cycle) +'_pre.h5')
        #mb_delete_paced_nodes(DEH, sample.split_var, to_keep = cycle+2)
        #mb_delete_small_nodes(DEH, sample.split_var)
        mb_clean_lower_levels(DEH)
        mb_substantiate_zeros(DEH)
        
        if set_scale > 0:
            DEH.scaling_factor = (set_scale)**(1/DEH.get_depth())
        
        print(DEH.get_end_nodes())
        DEH.nodes_per_cycle.append(list(DEH.nodes.keys()))
        
        
                
        
        
    #sparsify
    nu = mb_sparsifyII(DEH, data, npts, nruns, sample, split_var=split_var, rate=4)

    #delete nodes that fall below threshold
    #mb_delete_small_nodes(DEH, sample.split_var)
    
    mb_clean_lower_levels(DEH)
    mb_substantiate_zeros(DEH)   
    
    #shake
    mb_shake(DEH, data, npts, nruns, sample=sample,
                        split_var=split_var, penalty='nu')
    #equiliberate
    mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)
    DEH.save(DEH.save_name + 'FINAL.h5')
    
    

            
            
def mb_delete_paced_nodes(DEH, split_var, to_keep = 1, vmin = 10):
    K =[[(DEH.nodes[n].map**2).sum()/((DEH.nodes[n].map).sum()+1e-16),n] for n in DEH.get_base_endnodes()]
    K.sort()
    to_delete = (np.array(K[:-to_keep]).T)[1]
    print(to_delete)
    
    for n in to_delete:
        if n[-1]=='1':
            DEH.delete_node(n)
            
    for n in to_delete:
        if n[-1]=='0':
            DEH.delete_node(n)
            
            
            
def mb_clean_lower_levels(DEH):
    d = DEH.get_depth()
    for l in range(d,1,-1):
        nodes = [n for n in DEH.nodes if (len(n)==l) and n[-1]=='1']
        print(l,nodes)
        if len(nodes)==0:
            contra_nodes = [n for n in DEH.nodes if len(n)==l]
            for m in contra_nodes:
                DEH.delete_node(m)
            
            
def mb_substantiate_zeros(DEH):
    d = DEH.get_depth()
    for l in range(d):
        new_nodes = {}
        for n in DEH.nodes:
            if len(n)==l:
                if not (n+'0') in DEH.nodes:
                    new_nodes[n+'0'] = deh.Node(spatial_map=DEH.nodes[n].map, 
                                            classifier = copy.deepcopy(DEH.nodes[n].classifier))
        for n in new_nodes:
            DEH.nodes[n] = new_nodes[n]

    
def mb_sparsify(DEH, data, n_update_pts, n_runs, sample, split_var=(), rate=2, setpoint = -1,
                certain_growth=0, threshold=20):
    EPS = 1e-4
    DEH.reg = 0
    DEH.nu = 0
    if len(split_var)==0:
        split_var=data
    S = DEH.simple_predict(sample.split_var)
    i3w_init = deh.product_sum_3way(S).sum()/S.shape[-1]
    eL = DEH.remainder_at_level(sample.data, DEH.get_depth())
    obj = (np.sum((eL.T**2), axis=0)*sample.weights).mean()
    
    go_on = True
    ncycles = 1
    DEH.nu = obj
    old_nu = obj
    i3w_max = i3w_init
    while go_on:
        print("on cycle number ", ncycles)
        old_nodes = DEH.copy_nodes()
        ncycles +=1
        mb_equiliberate(DEH, data, n_update_pts, n_runs,
                        split_var=split_var)
        S = DEH.simple_predict(sample.split_var)
        i3w = deh.product_sum_3way(S).sum()/S.shape[-1]
        i3w_max = np.maximum(i3w, i3w_max)
        print(i3w, DEH.nu)
        maj_pix = np.sum(S>=0.5, axis=1)
        print(maj_pix)
        print(S.shape[-1] - maj_pix.sum())
        min_maj_pix = np.min(maj_pix)
        
        if setpoint < 0:
            if (min_maj_pix < 3) & (i3w < i3w_max/n_runs): #1 pix for each future class, 1 to be split
                go_on = False
            elif min_maj_pix.min() > (S.shape[-1] - maj_pix.sum()):
                go_on = False
        else:
            if i3w < (setpoint + EPS):
                go_on = False
        
        if certain_growth>0:
            print("testing certain growth", np.sum(maj_pix>threshold))
            if np.sum(maj_pix>threshold)<=certain_growth:
                go_on = False
        
        if go_on:
            old_nu = DEH.nu
            DEH.nu *= 2**(1/rate)
            mb_quick_alt(DEH, data, n_update_pts, split_var=split_var)
        else:
            for n in DEH.nodes: 
                try:
                    DEH.nodes[n].splitter = (np.copy(old_nodes[n].splitter[0]),
                                         old_nodes[n].splitter[1])
                    DEH.nodes[n].classifier = np.copy(old_nodes[n].classifier)
                except AttributeError:
                    DEH.nodes[n].classifier = np.copy(old_nodes[n].classifier)
            DEH.nu = old_nu
            return old_nu
        old_nu = DEH.nu
        DEH.nu = old_nu
    

def mb_sparsity_alternation(DEH, data, n_update_points, reg_level, n_runs, split_var=(), penalty='nu'):
    if len(split_var)==0:
        split_var = data
    DEH.reg = 0
    DEH.nu = 0
    i = 0
    
    while i < n_runs:
        i += 1
        if penalty == 'gamma':
            DEH.reg = reg_level*((i+1)%2)
        elif penalty == 'nu':
            DEH.nu = reg_level*((i+1)%2)
        mb_quick_alt(DEH, data, n_update_points, split_var=split_var)
        

        
def mb_reflate(DEH, data, n_update_pts, n_runs, sample, split_var=()):
    EPS = 1e-4
    DEH.reg = 0
    DEH.nu = 0
    DEH.eta=0
    DEH.eta_w=1/3
    if len(split_var)==0:
        split_var=data
        
    obj_record = mb_equiliberate(DEH, data, n_update_pts, n_runs,
                                 split_var=split_var, sample_cube=sample)
    objsll = np.array([obj_record[-i][-2] for i in range(1,n_runs+1)])
    objsoa = np.array([obj_record[-i][-1] for i in range(1,n_runs+1)])
    bound = objsll.mean()
    #obj_std = objs.std()
    #bound = obj_mean
    gain = objsll.mean()
    i=0
    go_on=True
    while i<n_runs:
        i += 1
        DEH.eta = 5
        size = n_update_pts//n_runs * i
        for j in range(n_runs):
            mb_equiliberate(DEH, data, size, n_runs,
                        split_var=split_var, sample_cube=sample)
        DEH.eta = 0 
        mb_equiliberate(DEH, data, n_update_pts, n_runs,
                        split_var=split_var, sample_cube=sample)
        
        
        
        
        
        
def mb_relax(DEH, data, npts, nruns, split_var, sample_cube):
    #DEH.shrink=1.0*(1-1/nruns)
    for Ln in range(0,DEH.get_depth()):
        print("relaxing level", Ln)
        nodes = [n for n in DEH.nodes if len(n) == Ln]
        #print(nodes)
        DEH.shrink=1.0*(1-1/((Ln+1)**2*nruns))
        mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample_cube, node=nodes)
        DEH.shrink=1
        mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample_cube, node=nodes)
        
        
        
        
        
def mb_shake(DEH, data, n_update_pts, n_runs, sample, split_var=(), penalty='nu', rate=2,
            positive=True, init_bound=0):
    EPS = 1e-4
    DEH.reg = 0
    DEH.nu = 0
    if len(split_var)==0:
        split_var=data
        
    obj_record = mb_equiliberate(DEH, data, n_update_pts, n_runs,
                                 split_var=split_var, sample_cube=sample)
    objsll = np.array([obj_record[-i][-2] for i in range(1,n_runs+1)])
    objsoa = np.array([obj_record[-i][-1] for i in range(1,n_runs+1)])
    if init_bound==0:
        bound = objsll.mean()
    else:
        bound = np.minimum(init_bound, objsll.mean())
    #obj_std = objs.std()
    #bound = obj_mean
    if positive:
        gain = objsll.mean()
    else:
        gain = - objsll.mean()
    i=0
    go_on=True
    while go_on:
        i += 1
        old_nodes = DEH.copy_nodes()
        mb_sparsity_alternation(DEH, data, n_update_pts, gain, n_runs, split_var=split_var, penalty=penalty)
        DEH.nu=0
        DEH.reg=0
        print("now it equiliberates", gain)
        obj_record = mb_equiliberate(DEH, data, n_update_pts, n_runs,
                                 split_var=split_var, sample_cube=sample)
        new_objsll = np.array([obj_record[-i][-2] for i in range(1,n_runs+1)])
        new_obj_mean = new_objsll[:(n_runs//2)].mean()
        new_obj_min = new_objsll.min()
        go_on = new_obj_min < bound
        bound = np.minimum(bound, new_obj_mean)
        print('objs',new_objsll)
        print(new_obj_min, bound, "bound")
        
        if i > n_runs**2:
            go_on = False
        if go_on:
            gain *= 2**(1/rate)
            
            
    for n in DEH.nodes: 
        try:
            DEH.nodes[n].splitter = (np.copy(old_nodes[n].splitter[0]),
                                 old_nodes[n].splitter[1])
            DEH.nodes[n].classifier = np.copy(old_nodes[n].classifier)
        except AttributeError:
            DEH.nodes[n].classifier = np.copy(old_nodes[n].classifier)  
    
    return bound
    
    
    
    
def mb_sparsifyII(DEH, data, n_update_pts, n_runs, sample, split_var=(), rate=2, setpoint = -1,
                certain_growth=0, threshold=20, penalty='nu'):
    EPS = 1e-4
    DEH.reg = 0
    DEH.nu = 0
    if len(split_var)==0:
        split_var=data
    S = DEH.simple_predict(sample.split_var)
    i3w_init = deh.product_sum_3way(S).sum()/S.shape[-1]
    eL = DEH.remainder_at_level(sample.data, DEH.get_depth())
    obj = (np.sum((eL.T**2), axis=0)*sample.weights).mean()
    
    ncycles = 1
    #DEH.nu = obj
    old_nu = obj
    i3w_max = i3w_init
    if penalty=='nu':
        end = DEH.get_depth()+1
    elif penalty=='gamma':
        end = DEH.get_depth()+2
    for level in range(2,end):
        if penalty=='nu':
            lev = level
            DEH.nu_level=lev
        elif penalty=='gamma':
            if level > DEH.get_depth():
                lev = level -1
                DEH.level_limit = lev
            else:
                lev = level
                DEH.level_limit = lev-1
        go_on=True
        ncycles = 1 
        DEH.simple_predict(sample.split_var)
        S = np.array([DEH.nodes[node].map for node in DEH.nodes if len(node)==lev])
        eL = DEH.remainder_at_level(sample.data, lev-1)
        obj = (np.sum((eL.T**2), axis=0)*sample.weights).mean()
        
        if penalty=='nu':
            DEH.nu_level=lev
            DEH.nu = obj
        elif penalty=='gamma':
            DEH.level_limit = lev
            DEH.reg = obj
        i3w_init = deh.product_sum_3way(S).sum()/S.shape[-1]
        if level <= DEH.get_depth():
            i3w_max = i3w_init
        else:
            i3w_max /= 2
        imax = n_runs*len(S)
        while go_on:
            print("on cycle number ", lev, ncycles)
            old_nodes = DEH.copy_nodes()
            ncycles +=1
            mb_equiliberate(DEH, data, n_update_pts, n_runs,
                            split_var=split_var)
            DEH.simple_predict(sample.split_var)
            S = np.array([DEH.nodes[node].map for node in DEH.nodes if len(node)==lev])
            i3w = deh.product_sum_3way(S).sum()/S.shape[-1]
            i3w_max = np.maximum(i3w, i3w_max)
            print(i3w, i3w_max, DEH.nu, DEH.reg)
            maj_pix = np.sum(S>=0.5, axis=1)
            print(maj_pix)
            print(S.shape[-1] - maj_pix.sum())
            min_maj_pix = np.min(maj_pix)
            imax = n_runs * np.sum(maj_pix>0)

            if setpoint < 0:
                if (i3w < np.maximum(1e-4,i3w_max/n_runs)): #1 pix for each future class, 1 to be split
                    print("i3w out")
                    go_on = False
                #elif min_maj_pix.min() > (S.shape[-1] - maj_pix.sum()):
                #    go_on = False
            else:
                if i3w < (setpoint + EPS):
                    print("setpoint out")
                    go_on = False
            
            if ncycles > imax:
                print("ncycles out", imax, ncycles)
                go_on=False

            if certain_growth>0:
                if lev==DEH.get_depth():
                    print("testing certain growth", np.sum(maj_pix>threshold))
                    if np.sum(maj_pix>threshold)<=certain_growth:
                        go_on = False

            if go_on:
                if penalty=='nu':
                    old_nu = DEH.nu
                    DEH.nu = 0
                    mb_quick_alt(DEH, data, n_update_pts, split_var=split_var)
                    DEH.nu = old_nu*2**(1/rate)
                elif penalty=='gamma':
                    old_gamma = DEH.reg
                    DEH.reg = 0
                    mb_quick_alt(DEH, data, n_update_pts, split_var=split_var)
                    DEH.reg = old_gamma*2**(1/rate)
            else:
                for n in DEH.nodes: 
                    try:
                        DEH.nodes[n].splitter = (np.copy(old_nodes[n].splitter[0]),
                                             old_nodes[n].splitter[1])
                        DEH.nodes[n].classifier = np.copy(old_nodes[n].classifier)
                    except AttributeError:
                        DEH.nodes[n].classifier = np.copy(old_nodes[n].classifier)
                #DEH.nu = old_nu
                #return old_nu
            #old_nu = DEH.nu
            #DEH.nu = old_nu    

            
def fg_ratio(DEH, node):
    mymap = DEH.nodes[node].map
    fg = mymap >= 0.5
    bg = mymap < 0.5
    return mymap[fg].sum()/(1e-16+mymap[bg].sum())


def fg_diff(DEH, node):
    mymap = DEH.nodes[node].map
    fg = mymap >= 0.5
    bg = mymap < 0.5
    return mymap[fg].sum()-(1e-16+mymap[bg].sum())
    

    
def mb_simple_growth(DEH, data, npts, nruns, split_var, sample,
           data_func = lambda x,y: x[y], split_func = lambda x,y: x[y],
           set_scale=-1, vm=3, shake=False, reflate=False, fg=False,
                    top_level=-1):
    #initialize first 2-split
    split_min = 2*vm+1
    DEH.load_data = data_func
    DEH.load_split = split_func

    DEH.nodes_per_cycle = [['']]
    DEH.neighbors = np.ones(data.shape[0])
    DEH.full_weights = np.ones(data.shape[0])
    #DEH.neighbors = np.zeros(data.shape[0])#deh.quick_nn(data.reshape(DEH.plot_size + (-1,)), k_size=1).flatten()
    #DEH.set_neighbor_weights(data, ())
    data = data

    DEH.get_full_weights()
    split_var = split_var

    DEH.get_full_weights()

    DEH.weights = sample.weights
    DEH.parameter_initialization(sample.data)

    DEH.nodes[''].splitter = (np.zeros(split_var.shape[1],dtype=np.float32),0)

    DEH.sparse_grow_node(sample.data, sample.split_var, '')
    if set_scale > 0:
        DEH.scaling_factor = (set_scale)**(1/DEH.get_depth())
    mb_equiliberate(DEH, data, npts, nruns,
                    split_var=split_var, sample_cube=sample)

    #if certain_growth:
    #    cg = 1
    #DEH.shrink=1.0*(1-1/nruns)
    #for Ln in range(1,DEH.get_depth()):
    #    nodes = [n for n in DEH.nodes if len(n) < Ln]
    #    mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample, node=nodes)

    #DEH.shrink=1.0
    #nu = mb_sparsifyII(DEH, data, npts, nruns, sample,
    #                 split_var=split_var, rate=4,
    #                 certain_growth=False, penalty='gamma')


    #delete nodes that fall below threshold
    if fg:
        mb_delete_fg_nodes(DEH, sample.split_var)
    else:
        mb_delete_small_nodes(DEH, sample.split_var, vmin=vm)
    mb_clean_lower_levels(DEH)
    mb_substantiate_zeros(DEH)
    #print(DEH.nodes)

    cycle = 0
    DEH.nodes_per_cycle.append(list(DEH.nodes.keys()))

    #while cycle < n_cycles:
    while len(DEH.nodes_per_cycle[-2]) < len(DEH.nodes_per_cycle[-1]):
        cycle += 1
        print(cycle, 'cycle')



        #split each previous endnode
        en = DEH.get_base_endnodes()
        DEH.simple_predict(sample.split_var)
        nodes_2_split = [n for n in en if (DEH.nodes[n].map >0.5).sum() > split_min]
        DEH.binarize_lmdas()
        DEH.lmda_2_map()
        DEH.weights = sample.weights
        DEH.nu = 0

        #if certain_growth:
        #    cg = len(DEH.get_end_nodes())

        for n in DEH.nodes:
            print(n,(DEH.nodes[n].map).sum())
        for n in en:
            print("node: ", n, (DEH.nodes[n].map >0.5).sum())
            if n in nodes_2_split:#(DEH.nodes[n].map >0.5).sum() > split_min:
                DEH.sparse_grow_node(sample.data, sample.split_var, n)
                DEH.weights = sample.weights
                old_full_weight = DEH.full_weights
                DEH.full_weights = sample.weights
                DEH.init_node_split(n, sample.data, nruns, n_pts=-1, split_var=sample.split_var,
                                   min_split=split_min)
                DEH.full_weights = old_full_weight
        DEH.simple_predict(sample.split_var)
        #DEH.level_scores = [(DEH.remainder_at_level(sample.data,i)**2).sum(axis=1).mean()\
        #                    for i in range(DEH.get_depth()+1)]
        if top_level > 0:
            if DEH.get_depth() >= top_level:
                DEH.level_scores = (top_level)*[1] + (DEH.get_depth()-top_level+1)*[0.5]

        if set_scale > 0:
            DEH.scaling_factor = (set_scale)**(1/DEH.get_depth())

        #for k in range(2):
        #DEH.nu = 0
        #print("equilib")
        mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample, spect=False)
        if reflate:
            mb_reflate(DEH, data, npts, nruns, sample, split_var=split_var)
        
        if shake:
            oeo = DEH.only_ends
            #mb_shake(DEH, data, npts, nruns, sample=sample,
            #            split_var=split_var, penalty='gamma')
            #DEH.only_ends=True
            #mb_shake(DEH, data, npts, nruns, sample=sample,
            #            split_var=split_var, penalty='gamma')
            #DEH.only_ends=oeo
            #mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample, spect=False)
            bound1 = mb_shake(DEH, data, npts, nruns, sample=sample,
                        split_var=split_var, penalty='gamma')
            old_nodes = DEH.copy_nodes()
            bound2 = mb_shake(DEH, data, npts, nruns, sample=sample,
                        split_var=split_var, penalty='gamma', positive=False)
            if bound1<bound2:
                for n in DEH.nodes: 
                    try:
                        DEH.nodes[n].splitter = (np.copy(old_nodes[n].splitter[0]),
                                             old_nodes[n].splitter[1])
                        DEH.nodes[n].classifier = np.copy(old_nodes[n].classifier)
                    except AttributeError:
                        DEH.nodes[n].classifier = np.copy(old_nodes[n].classifier) 
            #mb_relax(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)
            mb_shake(DEH, data, npts, nruns, sample=sample,
                        split_var=split_var, penalty='gamma')
        else:
            mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)
        mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)   

        #shake###
        #mb_shake(DEH, data, npts, nruns, sample=sample,
        #                split_var=split_var, penalty='gamma')

        #nu = mb_sparsifyII(DEH, data, npts, nruns, sample, split_var=split_var, rate=2,
        #                certain_growth=0, threshold=0, penalty='gamma') # 2 originates from max k = 2

        #mb_sparsifyII(DEH, data, npts, nruns, sample, split_var=split_var, rate=2,
             #           certain_growth=cg+2, threshold=0) # 2 originates from max k = 2

        #delete nodes that fall below threshold
        #DEH.deh = DEH.copy()
        #mb_delete_small_nodes(DEH, sample.split_var, vmin=1)
        #mb_clean_lower_levels(DEH)
        #mb_substantiate_zeros(DEH)

        #if set_scale > 0:
        #    DEH.scaling_factor = (set_scale)**(1/DEH.get_depth())

        #DEH.shrink=1.0*(1-1/nruns)
        #for Ln in range(1,DEH.get_depth()):
        #    print("desparsifying level", Ln)
        #    nodes = [n for n in DEH.nodes if len(n) == Ln]
        #    mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample, node=nodes)

        #DEH.shrink=1.0
        #mb_shake(DEH, data, npts, nruns, sample=sample,
        #                split_var=split_var, penalty='gamma')


        #DEH.deh = DEH.copy()
        #mb_delete_small_nodes(DEH, sample.split_var, vmin=1)
        #mb_clean_lower_levels(DEH)
        #mb_substantiate_zeros(DEH)

        DEH.save(DEH.save_name + '_cycle_' + str(cycle) +'.h5')

        #mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)


        #nu = mb_sparsifyII(DEH, data, npts, nruns, sample, split_var=split_var, rate=2,
        #                certain_growth=0, threshold=20, penalty='gamma')
        #mb_sparsifyII(DEH, data, npts, nruns, sample, split_var=split_var, rate=2,
        #                certain_growth=cg+1, threshold=20)

        #delete nodes that fall below threshold
        DEH.deh = DEH.copy()
        #DEH.save(DEH.save_name + '_cycle_' + str(cycle) +'_pre.h5')
        #mb_delete_paced_nodes(DEH, sample.split_var, to_keep = cycle+2)
        n_orig = len(DEH.get_end_nodes()) + 1
        n_new = n_orig - 1
        while n_new < n_orig:
            n_orig = n_new
            DEH.simple_predict(sample.split_var)
            if fg:
                mb_delete_fg_nodes(DEH, sample.split_var)
            else:
                mb_delete_small_nodes(DEH, sample.split_var, vmin=vm)
            mb_delete_small_nodes(DEH, sample.split_var, vmin=vm)
            mb_clean_lower_levels(DEH)
            mb_substantiate_zeros(DEH)
            n_new = len(DEH.get_end_nodes())
       
        
        DEH.simple_predict(sample.split_var)
        #DEH.level_scores = [(DEH.remainder_at_level(sample.data,i)**2).sum(axis=1).mean()\
        #                    for i in range(DEH.get_depth()+1)]


        if set_scale > 0:
            DEH.scaling_factor = (set_scale)**(1/DEH.get_depth())

        print(DEH.get_end_nodes())
        DEH.nodes_per_cycle.append(list(DEH.nodes.keys()))
    
    n_new = len(DEH.get_end_nodes())
    n_orig = len(DEH.get_end_nodes())+1
    while n_new < n_orig:
        if shake:
            mb_shake(DEH, data, npts, nruns, sample=sample,
                        split_var=split_var, penalty='gamma')
        n_orig = n_new
        DEH.simple_predict(sample.split_var)
        if fg:
            mb_delete_fg_nodes(DEH, sample.split_var)
        else:
            mb_delete_small_nodes(DEH, sample.split_var, vmin=vm)
        mb_delete_small_nodes(DEH, sample.split_var, vmin=vm)
        mb_clean_lower_levels(DEH)
        mb_substantiate_zeros(DEH)
        n_new = len(DEH.get_end_nodes())
    


    #mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)
    DEH.save(DEH.save_name + 'FINAL.h5') 
        
        
        
def valid_fg_count(DEH):
    viables = []
    for n in DEH.nodes:
        if n+'1' in DEH.nodes:
            fg_rat = np.minimum(fg_ratio(DEH, n+'0'),fg_ratio(DEH, n+'1'))
            if fg_rat > 0:
                viables.append(n)
    return len(viables)
        
        
def N_top_fg_nodes(DEH, L):
    splitters_selected = [""]
    while len(splitters_selected)<L:
        viables = {}
        unselected_nodes = [n for n in DEH.nodes if n not in splitters_selected]
        for n in unselected_nodes:
            if n[:-1] in splitters_selected:
                if n+'1' in DEH.nodes:
                    viables[n]=np.minimum(fg_ratio(DEH, n+'0'),fg_ratio(DEH, n+'1'))
                    print(n, viables[n])
        print("selecting")
        splitters_selected.append(max(viables, key=viables.get))
    return splitters_selected


def expand_splitters(splitters):
    full_list = copy.deepcopy(splitters)
    for s in splitters:
        full_list.append(s+'0')
        full_list.append(s+'1')
    return list(set(full_list))


def mb_delete_least_positive_nodes(DEH, split_var, L):
    ben = DEH.get_base_endnodes()
    while len(ben)>L:
        to_delete=[]
        possibilities = {}
        DEH.simple_predict(split_var)
        for b in ben:
            possibilities[b]=DEH.nodes[b].map[DEH.nodes[b].map > 0.5].sum()
        to_delete.append(min(possibilities, key=possibilities.get))
        
        deletion_routing_table = list_delete_base_endnodes(DEH, to_delete)
        remove_from_list(DEH, deletion_routing_table)
        mb_clean_lower_levels(DEH)
        mb_substantiate_zeros(DEH)
        ben = DEH.get_base_endnodes()
        
    return possibilities[to_delete[0]]

def mb_delete_lowest_fg_nodes(DEH, split_var, L):
    ben = DEH.get_base_endnodes()
    while len(ben)>L:
        to_delete=[]
        possibilities = {}
        DEH.simple_predict(split_var)
        for b in ben:
            possibilities[b]=fg_ratio(DEH, b)
        to_delete.append(min(possibilities, key=possibilities.get))
        
        deletion_routing_table = list_delete_base_endnodes(DEH, to_delete)
        remove_from_list(DEH, deletion_routing_table)
        mb_clean_lower_levels(DEH)
        mb_substantiate_zeros(DEH)
        ben = DEH.get_base_endnodes()
        
    return possibilities[to_delete[0]]


def mb_delete_lower_fg_nodes(DEH, L):
    splitters_selected = N_top_fg_nodes(DEH, L)
    keep_list = expand_splitters(splitters_selected)
    reject_list = [n for n in DEH.nodes if n not in keep_list]
    print(keep_list, reject_list)
    while any(item in reject_list for item in DEH.get_base_endnodes()):
        ben = DEH.get_base_endnodes()
        to_delete=[]
        for b in ben:
            if b not in keep_list:
                to_delete.append(b)
            
        deletion_routing_table = list_delete_base_endnodes(DEH, to_delete)
        remove_from_list(DEH, deletion_routing_table)
        
    return reject_list

        
def mb_sequential_growth(DEH, data, npts, nruns, split_var, sample,
           data_func = lambda x,y: x[y], split_func = lambda x,y: x[y],
           set_scale=-1, shake=False, vm=1, max_L=-1, pos=False):
    #initialize first 2-split
    split_min = 2*vm+1
    DEH.load_data = data_func
    DEH.load_split = split_func

    DEH.nodes_per_cycle = [['']]
    DEH.neighbors = np.ones(data.shape[0])
    DEH.full_weights = np.ones(data.shape[0])
    #DEH.neighbors = np.zeros(data.shape[0])#deh.quick_nn(data.reshape(DEH.plot_size + (-1,)), k_size=1).flatten()
    #DEH.set_neighbor_weights(data, ())
    data = data

    DEH.get_full_weights()
    split_var = split_var

    DEH.get_full_weights()

    DEH.weights = sample.weights
    DEH.parameter_initialization(sample.data)

    DEH.nodes[''].splitter = (np.zeros(split_var.shape[1],dtype=np.float32),0)

    DEH.sparse_grow_node(sample.data, sample.split_var, '')
    if set_scale > 0:
        DEH.scaling_factor = (set_scale)**(1/DEH.get_depth())
    mb_equiliberate(DEH, data, npts, nruns,
                    split_var=split_var, sample_cube=sample)


    ##delete nodes that fall below threshold
    #mb_delete_lower_fg_nodes(DEH, 2)
    #mb_clean_lower_levels(DEH)
    #mb_substantiate_zeros(DEH)
    #print(DEH.nodes)

    cycle = 0
    DEH.nodes_per_cycle.append(list(DEH.nodes.keys()))
    go_on = True
    #while cycle < n_cycles:
    while go_on:#len(DEH.nodes_per_cycle[-2]) < len(DEH.nodes_per_cycle[-1]):
        cycle += 1
        print(cycle, 'cycle')



        #split each previous endnode
        en = DEH.get_base_endnodes()
        DEH.simple_predict(sample.split_var)
        nodes_2_split = [n for n in en if (DEH.nodes[n].map >0.5).sum() > split_min]
        DEH.binarize_lmdas()
        DEH.lmda_2_map()
        DEH.weights = sample.weights
        DEH.nu = 0

        #if certain_growth:
        #    cg = len(DEH.get_end_nodes())

        for n in DEH.nodes:
            print(n,(DEH.nodes[n].map).sum())
        for n in en:
            print("node: ", n, (DEH.nodes[n].map >0.5).sum())
            if n in nodes_2_split:#(DEH.nodes[n].map >0.5).sum() > split_min:
                DEH.sparse_grow_node(sample.data, sample.split_var, n)
                DEH.weights = sample.weights
                old_full_weight = DEH.full_weights
                DEH.full_weights = sample.weights
                DEH.init_node_split(n, sample.data, nruns, n_pts=-1, split_var=sample.split_var,
                                   min_split=split_min)
                DEH.full_weights = old_full_weight
        DEH.simple_predict(sample.split_var)
        #DEH.level_scores = [(DEH.remainder_at_level(sample.data,i)**2).sum(axis=1).mean()\
        #                    for i in range(DEH.get_depth()+1)]

        if set_scale > 0:
            DEH.scaling_factor = (set_scale)**(1/DEH.get_depth())

        #for k in range(2):
        #DEH.nu = 0
        #print("equilib")
        mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample, spect=False)
        
        if shake:
            mb_shake(DEH, data, npts, nruns, sample=sample,
                        split_var=split_var, penalty='gamma')
            mb_shake(DEH, data, npts, nruns, sample=sample,
                        split_var=split_var, penalty='gamma', positive=False)
            #mb_relax(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)
            mb_shake(DEH, data, npts, nruns, sample=sample,
                        split_var=split_var, penalty='gamma')
        else:
            mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)
        mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)   

        if max_L>0:
            go_on = cycle + 1 < max_L
        else:
            go_on = valid_fg_count(DEH) > cycle+1
        
        #n_orig = len(DEH.get_end_nodes()) + 1
        #n_new = n_orig - 1
        #while n_new < n_orig:
        #    n_orig = n_new
        DEH.save(DEH.save_name + '_cycle_' + str(cycle) +'.h5')
        
        DEH.simple_predict(sample.split_var)
        if pos:
            go_on = mb_delete_least_positive_nodes(DEH, sample.split_var, cycle+2) > 0
        else:
            go_on = mb_delete_lowest_fg_nodes(DEH, sample.split_var, cycle+2) > 0 
        ####mb_delete_lower_fg_nodes(DEH, cycle+1)
        mb_clean_lower_levels(DEH)
        mb_substantiate_zeros(DEH)
        #    n_new = len(DEH.get_end_nodes())
            


        #DEH.save(DEH.save_name + '_cycle_' + str(cycle) +'.h5')

        #mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)


        #nu = mb_sparsifyII(DEH, data, npts, nruns, sample, split_var=split_var, rate=2,
        #                certain_growth=0, threshold=20, penalty='gamma')
        #mb_sparsifyII(DEH, data, npts, nruns, sample, split_var=split_var, rate=2,
        #                certain_growth=cg+1, threshold=20)

        #delete nodes that fall below threshold
        DEH.deh = DEH.copy()
        #DEH.save(DEH.save_name + '_cycle_' + str(cycle) +'_pre.h5')
        #mb_delete_paced_nodes(DEH, sample.split_var, to_keep = cycle+2)
        
       
        
        DEH.simple_predict(sample.split_var)
        #DEH.level_scores = [(DEH.remainder_at_level(sample.data,i)**2).sum(axis=1).mean()\
        #                    for i in range(DEH.get_depth()+1)]


        if set_scale > 0:
            DEH.scaling_factor = (set_scale)**(1/DEH.get_depth())

        print(DEH.get_end_nodes())
        DEH.nodes_per_cycle.append(list(DEH.nodes.keys()))


    #mb_equiliberate(DEH, data, npts, nruns, split_var=split_var, sample_cube=sample)
    DEH.save(DEH.save_name + 'FINAL.h5') 
    
# general utilities
def desc_of_node(DEH, node):
    """
    Descendants of a node 
    """
    desclist =  [n for n in DEH.nodes if (len(n) == len(node)+1) and n[:len(node)]==node]
    return desclist


def list_delete_base_endnodes(DEH, to_delete_list):
    #first check that the nodes in the list really are base endnodes
    verified_bens = []
    not_deleted = []
    base_endnodes = DEH.get_base_endnodes()
    for n in to_delete_list:
        if n in base_endnodes:
            verified_bens.append(n)
        else:
            print(n, " is not a base endnode")
            not_deleted.append(n)
            
            
    #check for twin pairs
    single_deletes = []
    pairs = []
    for n in verified_bens:
        if n[-1]=='1':
            twin = n[:-1] + '0'
            if twin in verified_bens:
                pass
            else:
                single_deletes.append(n)
        else:
            twin = n[:-1] + '1'
            if twin in verified_bens:
                pairs.append([n, twin])
            else:
                single_deletes.append(n)
    
    
    delete_list = {}
    #iterate over pairs
    for p in pairs:
        delete_list[p[0]] = p[0][:-1]
        delete_list[p[1]] = 'x'
        delete_list[p[0][:-1]] = 'x'
        for n in DEH.nodes:
            if n[:len(p[1])]==p[1]:
                delete_list[n] = 'x'
            if n[:len(p[0])]==p[0]:
                delete_list[n] = n[:-1]
                
    #iterate over non-pairs
    #note, twins in this case are always preserved
    for s in single_deletes:
        #try:
        new_nodes, old_nodes = retained_nodes(DEH, delete_list)
        td = new_nodes[s]
        print(s, td)
        if s[-1]=='1':
            twin = td[:-1]+'0'
            #print(twin)
        else:
            twin = td[:-1]+'1'
        print('a', old_nodes[td[:-1]], new_nodes[old_nodes[td[:-1]]], 'itself','X')
        delete_list[old_nodes[td[:-1]]]='x'
        print('b', old_nodes[twin], new_nodes[old_nodes[twin]], 'twin', twin[:-1])
        delete_list[old_nodes[twin]]= twin[:-1]
        for n in new_nodes:
            if new_nodes[n][:len(td)]==td:
                print(n, new_nodes[n], 'itself','X')
                delete_list[n] = 'x'
            if new_nodes[n][:len(td)]==twin:
                print(n, new_nodes[n], 'twin', new_nodes[n][:len(td[:-1])] + new_nodes[n][(len(td[:-1])+1):])
                delete_list[n] = new_nodes[n][:len(td[:-1])] + new_nodes[n][(len(td[:-1])+1):]        
        #except KeyError:
        #    print("error",n)
        #    return delete_list, new_nodes, old_nodes
        
    return delete_list
            
    
def retained_nodes(DEH, rlist):
    new_nodes = {}
    old_nodes = {}
    for n in DEH.nodes:
        try:
            if rlist[n]=='x':
                pass
            else:
                new_nodes[n]=rlist[n]
                old_nodes[rlist[n]] = n
        except KeyError:
            new_nodes[n]=n
            old_nodes[n]=n
    return new_nodes, old_nodes


def remove_from_list(DEH, rlist):
    popped_list = []
    for r in rlist:
        if rlist[r]=='x':
            del DEH.nodes[r]
        else:
            DEH.nodes['y'+rlist[r]]=DEH.nodes.pop(r)
            popped_list.append('y'+rlist[r])
    
    for p in popped_list:
        DEH.nodes[p[1:]]=DEH.nodes.pop(p)


def mb_delete_fg_nodes(DEH, split_var):
    d = DEH.get_depth()
    ben = DEH.get_base_endnodes()
    to_delete = []
    for b in ben:
        if fg_ratio(DEH, b) < 1:
            to_delete.append(b)
            
    deletion_routing_table = list_delete_base_endnodes(DEH, to_delete)
    remove_from_list(DEH, deletion_routing_table)
    return deletion_routing_table        
        
        
def mb_delete_small_nodes(DEH, split_var, vmin = 10):
    d = DEH.get_depth()
    ben = DEH.get_base_endnodes()
    to_delete = []
    for b in ben:
        if np.sum(DEH.nodes[b].map>0.5) < vmin:
            to_delete.append(b)
            
    deletion_routing_table = list_delete_base_endnodes(DEH, to_delete)
    remove_from_list(DEH, deletion_routing_table)
    return deletion_routing_table
        
        
def old_mb_delete_small_nodes(DEH, split_var, vmin = 10):
    d = DEH.get_depth()
    ben = DEH.get_base_endnodes()
    for l in range(d+1,1,-1):
        mb_substantiate_zeros(DEH)
        DEH.simple_predict(split_var)
        to_delete = []
        for n in ben:
            if len(n)==l:
                if np.sum(DEH.nodes[n].map>0.5) < vmin:
                    to_delete.append(n)
        new_delete = []
        for n in to_delete:
            if n[-1]=='1':
                DEH.delete_node(n)
            else:
                new_delete.append(n)
                
        for n in new_delete:
            DEH.delete_node(n)

    