import numpy as np

Powell={'method': 'Powell',
        'maxiter': None,        # Maximum number of iterations
        }

Nelder_Mead={'method':'Nelder-Mead',
            'maxiter': None,         # Maximum number of iterations
            'maxfev': None,         # Maximum number of function evaluations
            'adaptive': False       # Use adaptive parameters
            }

CG={'method': 'CG',
    'norm': np.inf,            # Order of norm for convergence
    'eps': 1.4901161193847656e-08, # Step size for numerical derivatives
    'maxiter': None,        # Maximum number of iterations
    'c1': 1e-4,
    'c2': 0.4
    }

BFGS={'method': 'BFGS',
    'norm': np.inf,            # Order of norm for convergence
    'eps': 1.4901161193847656e-08, # Step size for numerical derivatives
    'maxiter': None,        # Maximum number of iterations
    'c1': 1e-4,
    'c2': 0.4
    }

L_BFGS_B={'method': 'L-BFGS-B',
        'maxcor': 10,           # Maximum number of variable metric corrections
        'eps': 1e-8,            # Step size for numerical derivatives
        'maxiter': 15000,       # Maximum number of iterations
        'maxls': 20,            # Maximum number of line search steps
        }

TNC={'method': 'TNC',
    'eps': 1e-8,            # Step size for numerical derivatives
    'scale': None,          # Scaling factors for variables
    'offset': None,         # Offset for variables
    'maxCGit': -1,          # Maximum CG iterations
    'eta': -1.0,            # Severity of line search
    'stepmx': 0.0,          # Maximum step for line search
    'accuracy': 0.0,        # Accuracy of solution
    'minfev': 0.0,          # Minimum function value decrease
    'maxfun': None,        # Maximum number of iterations
    'rescale':0
    }

COBYLA={'method': 'COBYLA',
        'rhobeg': 1.0,          # Reasonable initial changes to variables
        'maxiter': 1000,        # Maximum number of iterations
        'catol': 0.0            # Absolute tolerance for constraints
        }

SLSQP={'method': 'SLSQP',
        'maxiter': 100,         # Maximum number of iterations
        'eps': 1.4901161193847656e-08, # Step size for numerical derivatives
        }

trust_constr={'method': 'trust-constr',
            'maxiter': 1000,        # Maximum number of iterations
            'barrier_tol': 1e-8,    # Tolerance for barrier parameter
            'initial_constr_penalty': 1.0, # Initial penalty parameter
            'initial_tr_radius': 1.0, # Initial trust-region radius
            'initial_barrier_parameter': 0.1, # Initial barrier parameter
            'initial_barrier_tolerance': 0.1, # Initial barrier tolerance
            'factorization_method': None, # Matrix factorization method
            }

m_s={'gens':200,
   'elitism':True,
   'fitness_sharing': 0,
   'early_stopping': 0,
   'selection_type':0, # 0:tournament, 1:fps
   'tour_size': 5,
   'xo_prob': 0.9,
   'xo_types':[1,0,0,0], # [p0,p1,p2,p3] 0:random_xo, 1:cycle_xo, 2:PMX, 3:geometric_xo
   'window_size':0,
   'boundary_tol': 1e-6,
   'mutation_types':[1,0,0], # [prob1,prob2,prob3]
   'mut_ball_type':0,
   'mut_prob': 0.2,
   'ms': 0.2,
   'mutation_patience':-1,
   'minimum_search':1,
   'opt_options':Powell,
   'best_ind_viz':1, # 0: no viz, 1: viz, 2: save html viz, 3: save html gif, 4: save html viz and gif
   'plots':0,   # 0: no plots, 1: show plot, 2:save plot in saves_id
   'saves_id':None,
   'verbose':True,
     'model':'s'
   }

m_b1={'gens':200,
      'elitism':True,
      'fitness_sharing':0.08754908564826737,
      'early_stopping':0,
      'selection_type':0,
      'tour_size':4,
      'xo_prob': 0.31964513571443776,
      'xo_types':[0.2444669901467587,0.7021574770969413,0.024114948664836135,1-(0.2444669901467587+0.7021574770969413+0.024114948664836135)],
      'window_size': 0.8446241091187436,
      'boundary_tol': 1e-6,
      'mutation_types':[0.6894623300120759,0.2795054731968486,1-(0.6894623300120759+0.2795054731968486)],
      'mut_ball_type':0,
      'mut_prob': 0.4675442550969782,
      'ms': 0.1357757699761098,
      'mutation_patience': -1,
      'minimum_search': 1,
      'opt_options': Powell,
      'best_ind_viz': 0,  # 0: no viz, 1: viz, 2: save html viz, 3: save html gif, 4: save html viz and gif
      'plots': 0,  # 0: no plots, 1: show plot, 2:save plot in saves_id
      'saves_id': None,
      'verbose': False,
      'model': 'b1'
      }

m_b2={'gens':200,
      'elitism':True,
      'fitness_sharing':0.06556118187966084,
      'early_stopping':0,
      'selection_type':0,
      'tour_size':10,
      'xo_prob': 0.19449199925622981,
      'xo_types':[0.23427219511741645,0.10088796797267974,0.3499020244930515,1-(0.23427219511741645+0.10088796797267974+0.3499020244930515)],
      'window_size': 0.6026020082122444,
      'boundary_tol': 1e-6,
      'mutation_types':[0.7688583294487107,0.22313908989656445,1-(0.7688583294487107+0.22313908989656445)],
      'mut_ball_type':0,
      'mut_prob': 0.47314569209917917,
      'ms': 0.1110004736253334,
      'mutation_patience': -1,
      'minimum_search': 1,
      'opt_options': Powell,
      'best_ind_viz': 1,  # 0: no viz, 1: viz, 2: save html viz, 3: save html gif, 4: save html viz and gif
      'plots': 0,  # 0: no plots, 1: show plot, 2:save plot in saves_id
      'saves_id': None,
      'verbose': True,
      'model': 'b2'
      }


