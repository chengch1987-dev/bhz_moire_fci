cmake_minimum_required(VERSION 3.14)

project(bhz_moire_fci_ed_cpp LANGUAGES CXX)

find_package(Eigen3 REQUIRED)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../external/spectra/include/Spectra/HermEigsSolver.h")
    set(ED_SPECTRA_DEFAULT ON)
else()
    set(ED_SPECTRA_DEFAULT OFF)
endif()
option(ED_USE_SPECTRA "Build Spectra sparse eigensolver backend" ${ED_SPECTRA_DEFAULT})

if(ED_USE_SPECTRA)
    set(ED_SPECTRA_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../external/spectra/include")
    if(NOT EXISTS "${ED_SPECTRA_INCLUDE_DIR}/Spectra/HermEigsSolver.h")
        message(FATAL_ERROR "ED_USE_SPECTRA=ON but Spectra headers were not found under external/spectra/include")
    endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(ed_basis
    src/Basis.cpp
    src/DenseDiagonalization.cpp
    src/DenseSpectrumRunner.cpp
    src/DensityOperatorInput.cpp
    src/DispersionInput.cpp
    src/FermionOps.cpp
    src/HamiltonianTermInput.cpp
    src/ManyBodyChern.cpp
    src/MomentumSector.cpp
    src/OperatorApply.cpp
    src/PhysicalManyBodyOverlap.cpp
    src/SectorHamiltonianBuilder.cpp
    src/SpinfulBasis.cpp
    src/SpinfulMomentumSector.cpp
    src/SparseDiagonalization.cpp
    src/SparseEigenMatrix.cpp
    src/SparseMatrixBuilder.cpp
    src/StructureFactor.cpp
    src/TwistOrbitalOverlapInput.cpp
)

target_include_directories(ed_basis
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(ed_basis PUBLIC Eigen3::Eigen)
if(ED_USE_SPECTRA)
    target_include_directories(ed_basis PUBLIC ${ED_SPECTRA_INCLUDE_DIR})
    target_compile_definitions(ed_basis PUBLIC ED_USE_SPECTRA=1)
endif()

enable_testing()

add_executable(test_orbital tests/test_orbital.cpp)
target_link_libraries(test_orbital PRIVATE ed_basis)
add_test(NAME test_orbital COMMAND test_orbital)

add_executable(test_basis tests/test_basis.cpp)
target_link_libraries(test_basis PRIVATE ed_basis)
add_test(NAME test_basis COMMAND test_basis)

add_executable(test_momentum_sector tests/test_momentum_sector.cpp)
target_link_libraries(test_momentum_sector PRIVATE ed_basis)
add_test(NAME test_momentum_sector COMMAND test_momentum_sector)

add_executable(test_spinful_basis tests/test_spinful_basis.cpp)
target_link_libraries(test_spinful_basis PRIVATE ed_basis)
add_test(NAME test_spinful_basis COMMAND test_spinful_basis)

add_executable(test_spinful_momentum_sector tests/test_spinful_momentum_sector.cpp)
target_link_libraries(test_spinful_momentum_sector PRIVATE ed_basis)
add_test(NAME test_spinful_momentum_sector COMMAND test_spinful_momentum_sector)

add_executable(test_fermion_ops tests/test_fermion_ops.cpp)
target_link_libraries(test_fermion_ops PRIVATE ed_basis)
add_test(NAME test_fermion_ops COMMAND test_fermion_ops)

add_executable(test_sparse_matrix_builder tests/test_sparse_matrix_builder.cpp)
target_link_libraries(test_sparse_matrix_builder PRIVATE ed_basis)
add_test(NAME test_sparse_matrix_builder COMMAND test_sparse_matrix_builder)

add_executable(test_sector_hamiltonian_builder tests/test_sector_hamiltonian_builder.cpp)
target_link_libraries(test_sector_hamiltonian_builder PRIVATE ed_basis)
add_test(NAME test_sector_hamiltonian_builder COMMAND test_sector_hamiltonian_builder)

add_executable(test_dense_diagonalization tests/test_dense_diagonalization.cpp)
target_link_libraries(test_dense_diagonalization PRIVATE ed_basis)
add_test(NAME test_dense_diagonalization COMMAND test_dense_diagonalization)

add_executable(test_noninteracting_qwz_dispersion tests/test_noninteracting_qwz_dispersion.cpp)
target_link_libraries(test_noninteracting_qwz_dispersion PRIVATE ed_basis)
target_compile_definitions(test_noninteracting_qwz_dispersion PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME test_noninteracting_qwz_dispersion COMMAND test_noninteracting_qwz_dispersion)

add_executable(test_hamiltonian_term_input tests/test_hamiltonian_term_input.cpp)
target_link_libraries(test_hamiltonian_term_input PRIVATE ed_basis)
target_compile_definitions(test_hamiltonian_term_input PRIVATE ED_CPP_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME test_hamiltonian_term_input COMMAND test_hamiltonian_term_input)

add_executable(test_imported_qwz_projected_interaction tests/test_imported_qwz_projected_interaction.cpp)
target_link_libraries(test_imported_qwz_projected_interaction PRIVATE ed_basis)
target_compile_definitions(test_imported_qwz_projected_interaction PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME test_imported_qwz_projected_interaction COMMAND test_imported_qwz_projected_interaction)

add_executable(test_dense_spectrum_runner_helpers tests/test_dense_spectrum_runner_helpers.cpp)
target_link_libraries(test_dense_spectrum_runner_helpers PRIVATE ed_basis)
target_compile_definitions(test_dense_spectrum_runner_helpers PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
add_test(NAME test_dense_spectrum_runner_helpers COMMAND test_dense_spectrum_runner_helpers)

add_executable(run_dense_spectrum apps/run_dense_spectrum.cpp)
target_link_libraries(run_dense_spectrum PRIVATE ed_basis)

add_executable(run_spectrum apps/run_dense_spectrum.cpp)
target_link_libraries(run_spectrum PRIVATE ed_basis)

add_executable(run_structure_factor apps/run_structure_factor.cpp)
target_link_libraries(run_structure_factor PRIVATE ed_basis)

add_executable(run_manybody_chern apps/run_manybody_chern.cpp)
target_link_libraries(run_manybody_chern PRIVATE ed_basis)

add_executable(test_manybody_chern_helpers tests/test_manybody_chern_helpers.cpp)
target_link_libraries(test_manybody_chern_helpers PRIVATE ed_basis)
add_test(NAME test_manybody_chern_helpers COMMAND test_manybody_chern_helpers)

add_executable(test_twist_orbital_overlap_input tests/test_twist_orbital_overlap_input.cpp)
target_link_libraries(test_twist_orbital_overlap_input PRIVATE ed_basis)
add_test(NAME test_twist_orbital_overlap_input COMMAND test_twist_orbital_overlap_input)

add_executable(test_physical_manybody_overlap tests/test_physical_manybody_overlap.cpp)
target_link_libraries(test_physical_manybody_overlap PRIVATE ed_basis)
add_test(NAME test_physical_manybody_overlap COMMAND test_physical_manybody_overlap)

add_executable(test_density_operator_input tests/test_density_operator_input.cpp)
target_link_libraries(test_density_operator_input PRIVATE ed_basis)
target_compile_definitions(test_density_operator_input PRIVATE ED_CPP_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME test_density_operator_input COMMAND test_density_operator_input)

add_executable(test_operator_apply tests/test_operator_apply.cpp)
target_link_libraries(test_operator_apply PRIVATE ed_basis)
add_test(NAME test_operator_apply COMMAND test_operator_apply)

add_executable(test_structure_factor tests/test_structure_factor.cpp)
target_link_libraries(test_structure_factor PRIVATE ed_basis)
target_compile_definitions(test_structure_factor PRIVATE ED_CPP_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME test_structure_factor COMMAND test_structure_factor)

if(ED_USE_SPECTRA)
    add_executable(test_sparse_diagonalization tests/test_sparse_diagonalization.cpp)
    target_link_libraries(test_sparse_diagonalization PRIVATE ed_basis)
    target_compile_definitions(test_sparse_diagonalization PRIVATE ED_CPP_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/..")
    add_test(NAME test_sparse_diagonalization COMMAND test_sparse_diagonalization)
endif()
