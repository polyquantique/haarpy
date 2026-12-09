# Release 0.1.2

### New features
* Added functions `haar_integral_centered_unitary` and `centered_unitary_weingarten_function` to compute moments and Weingarten function of block-centered monomials of Haar-random unitary matrices respectively. (See [10.1007/s00222-024-01259-z](https://doi.org/10.1007/s00222-024-01259-z))
* Added a `powerset` function that yields all subsets of [n]:={0,1,...,n-1} for a given integer parameter n.

### Breaking changes
* The function `haar_integral_centered_permutation` based on [arXiv:2503.18453](https://arxiv.org/abs/2503.18453) Thm. 2.1 to compute moments of (single entry) centered monomials in random permutation matrices has been generalized based on [arXiv:2612.13224](https://arxiv.org/abs/2612.13224) to compture moments of block-centered monomials in random permutation matrices. A new parameter `centering_partition` that dictates the block-centering is now required.
* The function `weingarten_centered_permutation` has also been generalized based on the statement above. Once again, a new parameter `centering_partition` that dictates the block-centering is now required.

# Release 0.1.1

### New features
* Added functions in `circular_ensembles` to compute moments of the circular orthogonal and circular symplectic ensembles in [(#43)](https://github.com/polyquantique/haarpy/pull/43).
* Added a new module `quantum` allowing to compute moments of quantum groups (free symmetric and free orthogonal groups) [(#54)](https://github.com/polyquantique/haarpy/pull/54).
* Implemented the algorithm of Gorin and López to compute integrals over monomials of Haar-random orthogonal matrices [(#88)](https://github.com/polyquantique/haarpy/pull/88).
* Implemented the algorithm of Gorin to compute integrals over monomials of Haar-random unitary matrices [(#91)](https://github.com/polyquantique/haarpy/pull/91).

### Breaking changes

* `get_conjugacy_class()` : `degree` has been removed from the arguments since it is already contained in `permutation` [(#51)](https://github.com/polyquantique/haarpy/pull/51).
* `sympy` requirements went from `1.12` to `1.14`. The version `1.14` has improved the algorithm for inversion of symbolic matrices which is necessary to compute moments of quantum groups [(#54)](https://github.com/polyquantique/haarpy/pull/54).
* `haar_integral_unitary()` : `sequences` parameter as been replaced by parameters `monomial` and `monomial_conjugate` which separates the sequences between unitary matrix indices and conjugate unitary matrix indices [(#91)](https://github.com/polyquantique/haarpy/pull/91).

### Improvements

* Added references and examples to the docstrings. Slight modification to the docstring format  [(#47)](https://github.com/polyquantique/haarpy/pull/47).
* `get_conjugacy_class()` has been sped up [(#51)](https://github.com/polyquantique/haarpy/pull/51).
* `weingarten_...()` and `haar_integral_...()` have been sped up by building logic to simplify rational functions in `utils._simplify`  [(#53)](https://github.com/polyquantique/haarpy/pull/53).
* Added documentation [(#59)](https://github.com/polyquantique/haarpy/pull/59).

### Bug fixes

### Contributors

This release contains contributions from (in alphabetical order):

Yanic Cardin, Nicolás Quesada

# Release 0.0.6

### New features

* Added a new module `orthogonal` allowing the calculation of the orthogonal Weingarten function and its moments [(#28)](https://github.com/polyquantique/haarpy/pull/28).
* Added a new module `symplectic` allowing the calculation of the symplectic Weingarten function [(#31)](https://github.com/polyquantique/haarpy/pull/31).
* Added a new module `circular_ensembles` allowing the calculation of the circular orthogonal ensembles and circular symplectic ensembles Weingarten functions [(#32)](https://github.com/polyquantique/haarpy/pull/32).
* Added a new module `permutation` allowing the calculation of the permutation matrices and centered permuation matrices' Weingarten functions as well as their moments [(#36)](https://github.com/polyquantique/haarpy/pull/36).
* Added a new module `partition` allowing to generate partitions of a set as well as implementing some operations on them such as the meet and the join operations [(#36)](https://github.com/polyquantique/haarpy/pull/36).

### Breaking changes

* Certain functions have been renamed to improve clarity. The unitary Weingarten functions have been merged into a single isomorphic `weingarten_unitary()` function that can accept either a permutation or a conjugacy class as its first argument:
    * `haar_integral()` -> `haar_integral_unitary()`
    * `weingarten_class()` -> `weingarten_unitary()`
    * `weingarten_element()` -> `weingarten_unitary()` The argument `degree` has been removed for the degree of the symmetric group is already contained in both the permutation and the conjugacy class.
    * `coset_type()` -> `coset_type_representative()`

### Improvements

* The `README` has been improved to describe the expanding capabilities of `haarpy` [(#39)](https://github.com/polyquantique/haarpy/pull/39).

### Bug fixes

### Contributors

This release contains contributions from (in alphabetical order):

Yanic Cardin, Nicolás Quesada

# Release 0.0.5

### New features

* `haar_integral()` function has been added to the library. This function takes sequences of matrix indices and the dimension of the unitary group as arguments and returns the Haar integral over the unitary group. See README for an example on how to use this function.

### Breaking changes

* Certain functions have been renamed to improve clarity:
    * `get_class()` -> `get_conjugacy_class()`
    * `ssyt()` -> `semi_standard_young_tableaux()`
    * `bad_mapping()` -> `proper_border_strip()`
    * `murn_naka()` -> `murn_naka_rule()`
    * `sn_dimension()` -> `irrep_dimension()`
    * `ud_dimension()` -> `representation_dimension()`

### Improvements

* README has been updated with the previous function name changes. Some typos have been fixed. Examples of unitary Haar integrals have also been added to the README.
* Removed NumPy dependencies.
* Function caching.
* Automated tests and coverage report.

### Bug fixes

* Fixed a bug in `murn_naka_rule()` where certain Young tableaux with 2x2 square values were flagged as proper border-strip tableaux. In order to do so, the function `bad_mapping()` (now called `border_strip_tableau()`) has been rewritten so that it now returns True if the input Young tableau is a valid border-strip tableau.

### Contributors

This release contains contributions from (in alphabetical order):

Yanic Cardin, Nicolás Quesada

# Release 0.0.4

### New features

### Improvements

### Bug fixes

* Fixed a bug in `murn_naka()` where invalid tableau were not properly removed.

### Contributors

This release contains contributions from (in alphabetical order):

Yanic Cardin, Hubert de Guise, Matthew Duschenes, Nicolás Quesada

# Release 0.0.3

### New features

* First release with Weingarten functions for the unitary group.

### Improvements

### Bug fixes

### Contributors

This release contains contributions from (in alphabetical order):

Yanic Cardin, Hubert de Guise, Nicolás Quesada
