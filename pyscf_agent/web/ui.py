from __future__ import annotations

from pyscf_agent.resources.web import versioned_assets

import html
import json
import logging
from typing import Any, Sequence

from pyscf_agent.paths import resolve_work_dir
from pyscf_agent.backend.workflow import example_request
from pyscf_agent.registry import default_registry
from pyscf_agent.registry.platform import (
    DEFAULT_ANALYSIS,
    DEFAULT_PERIODIC_BASIS_SET,
    DENSITY_FITTING_AUXBASIS_RECOMMENDATIONS,
)
from pyscf_agent.web_assets.template import HTML_PAGE


LOGGER = logging.getLogger(__name__)
UI_OPTION_LABEL_KEYS = {
    'task_type.molecular': 'taskFamilyMolecular',
    'task_type.model_hamiltonian': 'taskFamilyModelHamiltonian',
    'task_type.periodic': 'taskFamilyPeriodic',
    'job.single_point': 'jobSinglePoint',
    'orbital_processing.none': 'localizationNone',
    'orbital_processing.boys': 'localizationBoys',
    'orbital_processing.pipek_mezey': 'localizationPipekMezey',
    'active_space.manual': 'activeSpaceManual',
    'active_space.occupation_window': 'activeSpaceOccupationWindow',
    'active_space.energy_window': 'activeSpaceEnergyWindow',
    'active_space.avas': 'activeSpaceAvas',
    'periodic_band_path.auto': 'periodicBandPathModeAuto',
    'periodic_band_path.seekpath': 'periodicBandPathModeSeekpath',
    'periodic_band_path.custom': 'periodicBandPathModeCustom',
    'periodic_band_path.explicit': 'periodicBandPathModeExplicit',
}
METHOD_LABELS = {
    'dft': 'DFT',
    'ccsd_t': 'CCSD(T)',
}
MODEL_SOLVER_LABELS = {
    'fci': 'Full CI',
    'ccsd_t': 'CCSD(T)',
}
ACTIVE_SPACE_SOLVER_LABELS = {
    'fci': 'Full CI',
    'block2_dmrg': 'block2 DMRG',
}
OUTPUT_LABELS = {
    'energy': 'Energy',
    'homo_lumo': 'HOMO/LUMO',
    'dipole': 'Dipole',
}
MODEL_OUTPUT_LABELS = {
    'strong_correlation_diagnostics': 'Strong correlation diagnostics',
}
PERIODIC_OUTPUT_LABELS = {
    'energy': 'Energy per cell',
    'band_gap': 'Mean-field band gap',
    'fermi_energy': 'Fermi level',
    'band_structure': 'High-symmetry band structure',
}
BASIS_OPTIONS = tuple(
    item.id
    for item in default_registry().option_values(
        'options.molecular.basis', backend_allowed=True
    )
)
AUXBASIS_LABELS = {
    '__off__': 'No density fitting',
    '': 'PySCF auto',
    'weigend+etb': 'weigend+etb',
    'def2-universal-jkfit': 'def2-universal-jkfit',
    'def2-svp-jkfit': 'def2-svp-jkfit',
    'def2-tzvp-jkfit': 'def2-tzvp-jkfit',
    'def2-qzvp-jkfit': 'def2-qzvp-jkfit',
    'cc-pvdz-jkfit': 'cc-pvdz-jkfit',
    'cc-pvtz-jkfit': 'cc-pvtz-jkfit',
    'aug-cc-pvdz-jkfit': 'aug-cc-pvdz-jkfit',
    'heavy-aug-cc-pvdz-jkfit': 'heavy-aug-cc-pvdz-jkfit',
}
AUXBASIS_OPTIONS = tuple(
    [('__off__', AUXBASIS_LABELS['__off__']), ('', AUXBASIS_LABELS[''])] + [
        (
            capability.id,
            AUXBASIS_LABELS.get(capability.id, capability.label),
        )
        for capability in default_registry().option_values(
            'options.molecular.auxbasis', backend_allowed=True
        )
    ]
)
METHOD_OPTIONS = tuple(
    (
        capability.id,
        METHOD_LABELS.get(capability.id, capability.label),
    )
    for capability in default_registry().capabilities(
        namespace='molecular.method', backend_allowed=True
    )
)
XC_OPTIONS = tuple(
    item.id
    for item in default_registry().option_values(
        'options.molecular.xc', backend_allowed=True
    )
)
MODEL_SOLVER_OPTIONS = tuple(
    (
        capability.id,
        MODEL_SOLVER_LABELS.get(capability.id, capability.label),
    )
    for capability in default_registry().capabilities(
        namespace='model_hamiltonian.solver',
        backend_allowed=True,
        ui_visible=True,
    )
)
DMET_REFERENCE_DENSITY_OPTIONS = tuple(
    (capability.id, capability.label)
    for capability in default_registry().capabilities(
        namespace='embedding.reference_density',
        backend_allowed=True,
        ui_visible=True,
    )
)
PERIODIC_METHOD_OPTIONS = tuple(
    (capability.id, METHOD_LABELS.get(capability.id, capability.label))
    for capability in default_registry().capabilities(
        namespace='periodic.method', backend_allowed=True
    )
)
PERIODIC_CORRELATION_OPTIONS = (
    ('none', 'Mean-field only'),
) + tuple(
    (capability.id, capability.label)
    for capability in default_registry().capabilities(
        namespace='embedding.method', backend_allowed=True, ui_visible=True
    )
    if capability.id in ('gw', 'hf_dmft', 'gw_dmft')
) + tuple(
    (capability.id, capability.label)
    for capability in default_registry().capabilities(
        namespace='periodic.solver', backend_allowed=True, ui_visible=True
    ) if capability.id == 'dmet'
)


def dmet_ui_contract():
    registry = default_registry()
    model = registry.capability('dmet', namespace='model_hamiltonian.solver').metadata
    periodic = registry.capability('dmet', namespace='periodic.solver').metadata
    providers = {item.provider_id: item.label for item in registry.providers_for()}
    return {
        'model': {
            'providers': [{'id': name, 'label': providers.get('provider.' + name, name)}
                          for name in model['supported_providers']],
            'default_provider': model['default_provider'],
            'defaults': {key: value['default'] for key, value in model['solver_options'].items()
                         if 'default' in value},
        },
        'periodic': {
            'defaults': {key: value['default'] for key, value in periodic['solver_options'].items()
                         if 'default' in value},
            'impurity_solvers': periodic['solver_options']['impurity_solver']['enum'],
        },
    }


def _periodic_dmet_controls(contract):
    labels = {
        'max_iterations': 'DMET iterations', 'energy_tolerance': 'Energy tolerance (Ha/cell)',
        'mean_field_density_tolerance': 'Mean-field density tolerance',
        'fit_max_iterations': 'Fit iterations', 'beta': 'DMET beta',
        'solver_tolerance': 'Impurity solver tolerance', 'solver_max_cycle': 'Impurity solver cycles',
        'solver_max_memory_mb': 'Impurity solver memory (MB)',
    }
    options = default_registry().capability('dmet', namespace='periodic.solver').metadata['solver_options']
    return '\n'.join(
        '<div><label for="{id}"><strong>{label}</strong></label>'
        '<input id="{id}" type="number" min="{minimum}" step="{step}" value="{value}"></div>'.format(
            id='periodic-dmet-' + key.replace('_', '-'), label=html.escape(label),
            minimum='1' if options[key]['type'] == 'integer' else '1e-12',
            step='1' if options[key]['type'] == 'integer' else 'any', value=contract['defaults'][key],
        ) for key, label in labels.items()
    )
PERIODIC_DMFT_IMPURITY_SOLVER_OPTIONS = tuple(
    (capability.id, capability.label)
    for capability in default_registry().capabilities(
        namespace='embedding.dmft_impurity_solver',
        backend_allowed=True,
        ui_visible=True,
    )
)
PERIODIC_DMFT_LOCALIZATION_OPTIONS = tuple(
    (capability.id, capability.label)
    for capability in default_registry().capabilities(
        namespace='embedding.localization', backend_allowed=True, ui_visible=True
    )
    if capability.id in ('iao', 'iao_pao')
)
PERIODIC_BASIS_OPTIONS = tuple(
    (capability.id, capability.label)
    for capability in default_registry().option_values(
        'options.periodic.basis', backend_allowed=True
    )
)
PERIODIC_PSEUDO_OPTIONS = tuple(
    (
        capability.id,
        '{0} ({1})'.format(capability.label, capability.constraints['element_range'])
        if capability.constraints.get('general') and capability.constraints.get('element_range')
        else capability.label,
    )
    for capability in default_registry().option_values(
        'options.periodic.pseudopotential', backend_allowed=True
    )
)
PERIODIC_XC_OPTIONS = tuple(
    (capability.id, capability.label)
    for capability in default_registry().option_values(
        'options.periodic.xc', backend_allowed=True
    )
)
PERIODIC_DENSITY_FITTING_OPTIONS = tuple(
    (capability.id, capability.label)
    for capability in default_registry().option_values(
        'options.periodic.density_fitting', backend_allowed=True
    )
)
PERIODIC_KPOINT_SCHEME_OPTIONS = tuple(
    (capability.id, capability.label)
    for capability in default_registry().option_values(
        'options.periodic.kpoint_scheme', backend_allowed=True
    )
)
PERIODIC_BAND_PATH_MODE_OPTIONS = tuple(
    (
        capability.id,
        capability.label,
        UI_OPTION_LABEL_KEYS.get('periodic_band_path.{0}'.format(capability.id)),
    )
    for capability in default_registry().option_values(
        'options.periodic.band_path_mode', backend_allowed=True
    )
)
PERIODIC_SMEARING_OPTIONS = tuple(
    (capability.id, capability.label)
    for capability in default_registry().option_values(
        'options.periodic.smearing', backend_allowed=True
    )
)
PERIODIC_EXXDIV_OPTIONS = tuple(
    (capability.id, capability.label)
    for capability in default_registry().option_values(
        'options.periodic.exxdiv', backend_allowed=True
    )
)
OUTPUT_OPTIONS = tuple(
    (
        capability.id,
        OUTPUT_LABELS.get(capability.id, capability.label),
    )
    for capability in default_registry().observables(
        namespace='molecular.observable',
        requestable=True,
        backend_allowed=True,
    )
    if capability.metadata.get('assistant_ui_output', True)
)
MODEL_OUTPUT_OPTIONS = tuple(
    (
        capability.id,
        MODEL_OUTPUT_LABELS.get(capability.id, capability.label),
    )
    for capability in default_registry().observables(
        namespace='model_hamiltonian.observable',
        requestable=True,
        backend_allowed=True,
    )
    if capability.metadata.get('assistant_ui_output', True)
)
PERIODIC_OUTPUT_OPTIONS = tuple(
    (
        capability.id,
        PERIODIC_OUTPUT_LABELS.get(capability.id, capability.label),
    )
    for capability in default_registry().observables(
        namespace='periodic.observable',
        requestable=True,
        backend_allowed=True,
    )
    if capability.metadata.get('assistant_ui_output', True)
)
TASK_FAMILY_OPTIONS = tuple(
    (
        capability.id,
        capability.label,
        UI_OPTION_LABEL_KEYS.get('task_type.{0}'.format(capability.id)),
    )
    for capability in default_registry().capabilities(
        namespace='task_type', backend_allowed=True
    )
)
JOB_OPTIONS = tuple(
    (
        capability.id,
        capability.label,
        UI_OPTION_LABEL_KEYS.get('job.{0}'.format(capability.id)),
    )
    for capability in default_registry().capabilities(
        namespace='molecular.job', backend_allowed=True
    )
)
LOCALIZATION_METHOD_OPTIONS = tuple(
    [('none', 'No localization', UI_OPTION_LABEL_KEYS['orbital_processing.none'])] + [
        (
            capability.id,
            capability.label,
            UI_OPTION_LABEL_KEYS.get('orbital_processing.{0}'.format(capability.id)),
        )
        for capability in default_registry().capabilities(
            namespace='molecular.orbital_processing', backend_allowed=True
        )
        if capability.metadata.get('localization_method') is True
    ]
)
ACTIVE_SPACE_METHOD_OPTIONS = tuple(
    (
        capability.id,
        capability.label,
        UI_OPTION_LABEL_KEYS.get('active_space.{0}'.format(capability.id)),
    )
    for capability in default_registry().capabilities(
        namespace='molecular.active_space', backend_allowed=True
    )
)
ACTIVE_SPACE_SOLVER_OPTIONS = tuple(
    (
        capability.id,
        ACTIVE_SPACE_SOLVER_LABELS.get(capability.id, capability.label),
    )
    for capability in default_registry().capabilities(
        namespace='molecular.active_space_solver', backend_allowed=True
    )
)
UI_STRINGS = {
    'pageTitle': 'Calculation Assistant',
    'heroTitle': 'Calculation Assistant',
    'heroDescription': 'Individual task calculation',
    'openStudyAgent': 'Planner Agent',
    'configTitle': 'Task Setup',
    'labelTaskFamily': 'System',
    'taskFamilyMolecular': 'Molecular Electronic Structure',
    'taskFamilyModelHamiltonian': 'Model Hamiltonian',
    'taskFamilyPeriodic': 'Periodic Electronic Structure',
    'taskSessionsTitle': 'Tasks',
    'newTask': 'New Task',
    'taskSessionMolecular': 'Molecular Task',
    'taskSessionModelHamiltonian': 'Model Task',
    'taskSessionPeriodic': 'Periodic Task',
    'taskStatusDraft': 'Draft',
    'taskStatusReady': 'Ready',
    'taskStatusChanged': 'Changed',
    'taskStatusRunning': 'Calculating',
    'taskStatusCancelled': 'Cancelled',
    'taskStatusCompleted': 'Completed',
    'taskStatusFailed': 'Failed',
    'taskStarted': 'Started a new task session',
    'builderInputLinked': 'The model Hamiltonian input generated by the builder is linked to the current task.',
    'workDirLockedHint': 'Locked to the actual run directory',
    'labelWorkDir': 'Work Directory',
    'labelExecutionTarget': 'Execution',
    'labelResourceProfile': 'Resource Profile',
    'workDirPlaceholder': 'Leave empty to use the default directory shown below',
    'effectiveWorkDirLabel': 'Using',
    'labelModelSolver': 'Model Solver',
    'previewModelHamiltonian': 'Preview Structure',
    'modelHamiltonianPreviewTitle': 'Model Structure Preview',
    'modelHamiltonianPreviewEmpty': 'Generate an input file with the builder to preview the model graph here.',
    'modelHamiltonianPreviewLoading': 'Reading model structure...',
    'modelHamiltonianPreviewFailed': 'Model structure preview failed',
    'modelHamiltonianPreviewTruncated': 'Graph preview truncated to the first sites and bonds.',
    'modelHamiltonianPreviewNoSites': 'The input file does not contain drawable sites.',
    'openModelHamiltonianBuilder': 'Open Model Hamiltonian Builder',
    'modelHamiltonianMissingFile': 'Generate a model Hamiltonian PySCF input file with the builder UI first.',
    'modelHamiltonianPrepared': 'The model Hamiltonian request is ready. You can confirm the calculation.',
    'periodicStructureTitle': 'Periodic Structure',
    'labelPeriodicFormat': 'Structure Format',
    'labelPeriodicFile': 'Read Structure File',
    'labelPeriodicStructure': 'POSCAR / CIF Content',
    'periodicStructurePlaceholder': 'Upload or paste POSCAR/CIF content',
    'previewPeriodicStructure': 'Check Structure',
    'periodicPreviewEmpty': 'Upload or paste a POSCAR/CIF file, then check the structure.',
    'periodicPreviewLoading': 'Parsing periodic structure...',
    'periodicPreviewFailed': 'Periodic structure parsing failed',
    'labelPeriodicBasis': 'Periodic Basis',
    'labelPeriodicPseudo': 'Pseudopotential',
    'labelPeriodicMethod': 'Method',
    'labelPeriodicXc': 'XC Functional',
    'labelPeriodicKmesh': 'k-point Mesh',
    'labelPeriodicKpointScheme': 'k-point Scheme',
    'labelPeriodicBandPathMode': 'Band Path',
    'periodicBandPathModeAuto': 'Auto',
    'periodicBandPathModeSeekpath': 'SeeK-path Primitive Cell',
    'periodicBandPathModeCustom': 'Custom Points',
    'periodicBandPathModeExplicit': 'Explicit Coordinates',
    'labelPeriodicBandPath': 'High-symmetry Path',
    'periodicBandPathPlaceholder': 'For example, GXWKGLUWLK,UX',
    'labelPeriodicBandSpecialPoints': 'Reduced Special-point Coordinates',
    'periodicBandSpecialPointsPlaceholder': 'G = 0, 0, 0\nX = 0.5, 0, 0.5',
    'labelPeriodicBandPathNpoints': 'Band-path Points',
    'labelPeriodicBandPathReferenceDistance': 'Path Spacing (1/Angstrom)',
    'labelPeriodicBandPathSymprec': 'Symmetry Tolerance (Angstrom)',
    'periodicNumericsTitle': 'Numerical Controls',
    'labelPeriodicKpointShift': 'k-point Shift (mesh steps)',
    'labelPeriodicPrecision': 'Integral Precision',
    'labelPeriodicKeCutoff': 'Plane-wave Auxiliary Cutoff (Hartree)',
    'labelPeriodicFftMesh': 'FFT Mesh (blank for automatic)',
    'labelPeriodicDensityFitting': 'Density Fitting',
    'labelPeriodicDfAuxbasis': 'Auxiliary Gaussian Basis (optional)',
    'periodicDfAuxbasisPlaceholder': 'GDF / MDF only; blank for automatic',
    'labelPeriodicExxdiv': 'Exact-exchange Divergence Treatment',
    'labelPeriodicSmearing': 'Occupation Smearing',
    'labelPeriodicSmearingSigma': 'Smearing Sigma (Hartree)',
    'labelPeriodicSmearingFixSpin': 'Fix alpha / beta electron counts separately',
    'labelPeriodicSpin': 'Spin (Nalpha - Nbeta)',
    'periodicMissingStructure': 'Upload or paste a POSCAR/CIF structure first.',
    'periodicPrepared': 'The periodic request is ready. You can confirm the calculation.',
    'labelAtom': 'Molecular Structure',
    'sectionStructure': 'Structure',
    'sectionCalculationSettings': 'Calculation Settings',
    'sectionSpinParameters': 'Charge and Spin',
    'sectionActiveSpace': 'Active Space',
    'labelBasis': 'Basis Set',
    'labelMethod': 'Method',
    'labelXc': 'XC Functional',
    'labelJob': 'Job Type',
    'jobSinglePoint': 'single point',
    'labelCharge': 'Charge',
    'labelSpin': 'Spin (Nα - Nβ)',
    'labelRestricted': 'Reference Type',
    'restrictedAuto': 'Auto',
    'restrictedTrue': 'Restricted',
    'restrictedFalse': 'Unrestricted',
    'summaryItemLabel': 'Item',
    'summaryValueLabel': 'Value',
    'labelDensityFittingAuxbasis': 'Density Fitting / Auxiliary Basis',
    'densityFittingOff': 'No density fitting',
    'densityFittingAuxbasisAuto': 'PySCF auto auxiliary basis',
    'labelLocalizationMethod': 'Orbital Localization',
    'labelLocalizationScope': 'Localization Use',
    'localizationNone': 'No localization',
    'localizationBoys': 'Boys',
    'localizationPipekMezey': 'Pipek-Mezey',
    'localizationScopeAnalysis': 'Result Analysis',
    'localizationScopeActiveSpace': 'block2 active space',
    'labelActiveSpace': 'Enable Active Space',
    'labelActiveSpaceMethod': 'Selection Mode',
    'labelActiveSpaceSolver': 'Active-space solver',
    'labelAvasTargets': 'AVAS AO/fragment targets',
    'labelAvasThreshold': 'AVAS threshold',
    'avasTargetsPlaceholder': 'e.g. Fe 3d or atom:0,1',
    'activeSpaceManual': 'Manual',
    'activeSpaceOccupationWindow': 'Occupation Window',
    'activeSpaceEnergyWindow': 'Energy Window',
    'activeSpaceAvas': 'AVAS AO/fragment projection',
    'labelNcas': 'Active Orbital Count',
    'labelNelecas': 'Active Electrons',
    'labelActiveOrbitals': 'Active Orbital Indices',
    'activeOrbitalsPlaceholder': '0-based, e.g. 4,5,6,7; unrestricted: alpha:4,5; beta:4,5',
    'nelecasPlaceholder': 'e.g. 6 or 3,3',
    'activeSpaceSummaryEmpty': 'No active space selected',
    'activeSpaceScreenButton': 'Auto Select',
    'activeSpaceManualEditor': 'Active Space Contract',
    'orbitalBasisSection': 'Orbital Basis and Ordering',
    'labelOrbitalOrdering': 'DMRG Orbital Ordering',
    'orbitalOrderingCanonical': 'Canonical',
    'orbitalOrderingFiedler': 'Fiedler',
    'orbitalOrderingManual': 'Manual',
    'labelManualOrbitalOrder': 'Manual Permutation',
    'manualOrbitalOrderPlaceholder': 'e.g. 0,2,1,3',
    'stateTargetSection': 'Low-Energy States',
    'labelStateTargetNroots': 'Number of Roots',
    'labelStateAverageWeights': 'State-average Weights',
    'stateAverageWeightsPlaceholder': 'e.g. 0.5,0.5; blank means equal weights',
    'postCasSection': 'Post-CAS Correction',
    'labelScNevpt2': 'SC-NEVPT2 correction',
    'labelScNevpt2Root': 'Root',
    'labelScNevpt2DensityFit': 'Density fitting',
    'activeSpaceScreeningStarted': 'Starting automatic active-space selection and generating ActiveSpaceAudit evidence.',
    'activeSpaceApprove': 'Approve Active Space',
    'labelRequest': 'Message',
    'atomPlaceholder': 'Example: O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
    'requestPlaceholder': 'Example: Water single-point with B3LYP/6-31G.',
    'approvalAssumptionsTitle': 'Geometry Assumptions',
    'approvalAtomTitle': 'Structure Draft To Review',
    'approvalAtomPlaceholder': 'Review or edit the structure draft here',
    'approvalActiveSpaceEvidenceTitle': 'Active Space Evidence',
    'approvalActiveSpaceTitle': 'Active Space To Review',
    'approvalActiveSpacePlaceholder': 'Review or edit the active_space JSON',
    'approvalActiveSpaceSystemMessage': 'Automatic active-space selection generated a candidate. Review the structured proposal below.',
    'approvalActiveSpaceDirectSystemMessage': 'The CASSCF/CASCI request contains an unapproved active space. Review the structured proposal below.',
    'approvalActiveSpaceSource': 'This active space came from ActiveSpaceAudit.',
    'approvalActiveSpacePreparedSource': 'This active space came from the prepared, unapproved CAS request.',
    'approvalActiveSpaceDirectSource': 'This active space came from the CAS request paused by validation.',
    'approvalActiveSpaceRunsAfterConfirm': 'Confirmation will prepare an active-space request; click Start Calculation to run it.',
    'approvalActiveSpaceReviewTitle': 'Active Space Proposal',
    'approvalActiveSpaceOrbitalsTitle': 'Selected Orbitals',
    'approvalActiveSpaceJsonEditor': 'Advanced JSON Edit',
    'run': 'Prepare Request',
    'runLoading': 'Preparing...',
    'analyzeResult': 'Analyze Results',
    'analyzeLoading': 'Analyzing...',
    'analyzeUnavailable': 'LLM is not configured',
    'refreshStatus': 'Status',
    'refreshingStatus': 'Refreshing...',
    'clear': 'Clear',
    'stop': 'Stop',
    'stopping': 'Stopping...',
    'conversationTitle': 'Assistant Conversation',
    'summaryTitle': 'Result Overview',
    'summaryDescription': 'A compact view of execution results, diagnostics, and trace data from task_report.',
    'statStatusLabel': 'Execution Status',
    'statRetryLabel': 'Retry Count',
    'statAttemptsLabel': 'Attempts',
    'structuredResultsSummary': 'Structured Results',
    'strongCorrelationDiagnosticsTitle': 'Strong Correlation Diagnostics',
    'strongCorrelationDiagnosticsEmpty': 'Strong correlation diagnostics were not requested',
    'activeSpaceAuditTitle': 'Active Space Audit',
    'activeSpaceAuditEmpty': 'ActiveSpaceAudit was not generated',
    'diagnosticDataAnalysisTitle': 'Data Analysis',
    'diagnosticLevelTitle': 'Correlation Level',
    'diagnosticMethodTitle': 'Method Recommendation',
    'llmResultAnalysisTitle': 'Analyze Results',
    'llmResultAnalysisEmpty': 'LLM result analysis has not been requested yet',
    'llmResultAnalysisUnavailable': 'LLM is not configured for result analysis',
    'inputPreviewSummary': 'PySCF Input Preview',
    'rawOutputSummary': 'Raw Output And Debug Text',
    'defaultsAndRetriesTitle': 'Defaults And Retries',
    'diagnosticsTitle': 'Errors And Missing Info',
    'attemptsTitle': 'Attempt History',
    'summaryRequestLabel': 'Request Summary',
    'summaryDefaultsLabel': 'Defaults',
    'summaryGeneratedLabel': 'Auto-generated',
    'summaryPrecisionLabel': 'Precision Note',
    'sourceLlm': 'LLM parsed request',
    'sourceStructuredSeed': 'Structured form request',
    'sourceFallback': 'LLM not used; form submitted directly',
    'sourceLlmUnavailable': 'LLM unavailable',
    'sourceEmptyInput': 'Input incomplete',
    'llmScopeUnknown': 'Unknown',
    'llmScopeSupported': 'LLM called; structured output available',
    'llmScopeUnsupported': 'LLM called; fell back to text JSON parsing',
    'llmScopeDisabled': 'LLM not configured',
    'llmScopePending': 'LLM status pending',
    'summaryApprovalPending': 'A structure draft is waiting for approval',
    'summaryNeedsInput': 'More information is required before execution',
    'summaryEmpty': 'Waiting for input',
    'statusNotRun': 'Not run',
    'statusPrepared': 'Ready to run',
    'statusNeedsInput': 'Needs input',
    'statusNeedsReview': 'Review required',
    'statusChanged': 'Configuration changed',
    'statusCalculating': 'Calculating',
    'statusQueued': 'Queued',
    'statusRunning': 'Running',
    'statusCompleted': 'Completed',
    'statusFailed': 'Failed',
    'statusCancelled': 'Cancelled',
    'preparationReadyNote': 'The request is prepared. No calculation has been run yet.',
    'preparationNeedsInputNote': 'Complete the highlighted input before preparing the request again.',
    'preparationReviewNote': 'The request requires human approval before it can run.',
    'preparationChangedNote': 'The calculation configuration changed. Prepare the request again before running it.',
    'molecularStructureRequired': 'Enter coordinates in Molecular Structure, or describe the molecular structure to generate in Message.',
    'configurationChangedMessage': 'The configuration changed. Prepare the request again before starting the calculation.',
    'block2SolverRequiresCas': 'block2 DMRG is available only as an active-space solver for CASCI or CASSCF. Select CASCI or CASSCF first.',
    'block2SolverDependencyHint': 'The selected local or remote execution environment must provide the optional {dependency} package: `python -m pip install {dependency}`.',
    'noDefaultsOrRetries': 'No defaults were applied and no retries were needed',
    'defaultsAndRetriesEmpty': 'No defaults were applied and no retries were needed',
    'noDiagnostics': 'No diagnostics',
    'diagnosticsEmpty': 'No errors or missing information',
    'attemptsEmpty': 'No attempts yet',
    'notExecutedYet': 'Not executed yet',
    'noPyscfOut': 'No pyscf_out output',
    'sameAsPyscfOut': 'Same as pyscf_out; duplicate display omitted',
    'noAgentOut': 'No agent_out output',
    'noStderrAnalysis': 'No raw_stderr / analysis_text output',
    'runPreparing': 'Preparing the request. Please wait...',
    'runStarted': 'The task has started running.',
    'runCompleted': 'The task completed successfully.',
    'runEnded': 'The task has finished.',
    'prepareFailed': 'Request preparation failed',
    'runFailed': 'Execution failed',
    'runCancelled': 'The calculation was stopped by the user.',
    'runCancellationFailed': 'The calculation could not be stopped',
    'runStatusUnavailable': 'The current task does not have a JobHandle to inspect.',
    'runStatusUpdated': 'Current task status: {state}. {message}',
    'runStatusRefreshFailed': 'Status refresh failed',
    'runConnectionInterrupted': 'Status polling was interrupted; the remote task was not stopped. Click Status to query it again.',
    'requestFailed': 'Request failed',
    'analyzeNotConfigured': 'LLM is not configured for result analysis.',
    'analyzeNoResult': 'There is no execution result to analyze yet.',
    'analyzeGenerating': 'Generating the formal result analysis. Please wait...',
    'analyzeFailed': 'Analysis failed',
    'analyzeDone': 'The formal result analysis is ready.',
    'analyzeEmptyResult': 'Analysis finished, but the returned content was empty.',
    'openWiki': 'Wiki',
    'wikiExtract': 'Extract and Stage Wiki Candidates',
    'wikiExtractLoading': 'Extracting Wiki candidates...',
    'wikiExtractDone': '{count} Wiki candidates staged. Open them for review.',
    'wikiExtractReused': 'Found {count} previously staged candidates for this analysis.',
    'wikiExtractEmpty': 'No Wiki candidates were found in this analysis.',
    'wikiExtractFailed': 'Wiki candidate extraction failed',
    'wikiReviewCandidate': 'Review candidate',
    'approvalEmptyDraft': 'The structure draft cannot be empty. Edit it before confirming, or cancel this draft.',
    'approvalInvalidActiveSpace': 'The active-space JSON could not be parsed or is missing ncas/nelecas/orbital_indices. An AVAS selection also needs its orbitals in initial_mo_coeff.',
    'approvalFailed': 'Approval state update failed',
    'approvalConfirmed': 'The structure draft has been confirmed.',
    'approvalActiveSpaceConfirmed': 'The active space has been approved and an active-space request is ready.',
    'approvalCanceled': 'This structure draft was canceled. You can keep adding constraints or fill in the structure manually.',
    'approvalActiveSpaceCanceled': 'This active-space candidate was canceled. You can screen again or fill CAS parameters manually.',
    'continueEditingPrompt': 'Please continue by providing the molecular structure or refining your request.',
    'computeReady': '',
    'approvalGeneratedSource': 'This structure came from the default molecule draft.',
    'approvalLlmSource': 'This structure was drafted by the LLM from your description.',
    'approvalNeedsInputAfterConfirm': 'Still required after confirmation',
    'approvalRunsImmediately': 'The calculation will start immediately after confirmation.',
    'diagnosticMissingField': 'Missing field',
    'confirmAndContinue': 'Confirm And Continue',
    'cancel': 'Cancel',
    'confirmCompute': 'Start Calculation',
    'systemLabel': 'System',
    'assistantLabel': 'Assistant',
    'userLabel': 'You',
}


def _build_options(options: Sequence[Any], selected: str) -> str:
    rendered = []
    for option in options:
        label_key = None
        if isinstance(option, tuple) and len(option) >= 3:
            value, label, label_key = option[:3]
        elif isinstance(option, tuple):
            value, label = option
        else:
            value = label = option
        attrs = ' selected' if value == selected else ''
        if label_key:
            attrs += ' data-label-key="{0}"'.format(html.escape(str(label_key), quote=True))
        rendered.append(
            '<option value="{value}"{attrs}>{label}</option>'.format(
                value=html.escape(str(value)),
                attrs=attrs,
                label=html.escape(str(label)),
            )
        )
    return '\n'.join(rendered)


def _build_output_options(selected_outputs: Sequence[str], output_options: Sequence[tuple]) -> str:
    rendered = []
    selected = set(selected_outputs or [])
    if not selected:
        selected = {'energy'}
    for value, label in output_options:
        checked = ' checked' if value in selected else ''
        rendered.append(
            '<label class="checkbox-item"><input type="checkbox" name="outputs" value="{value}"{checked}>{label}</label>'.format(
                value=html.escape(value),
                checked=checked,
                label=html.escape(label),
            )
        )
    return '\n'.join(rendered)


@versioned_assets
def build_index_html(*, llm_request_builder_module: Any = None) -> str:
  try:
    example = json.loads(example_request())
  except (TypeError, json.JSONDecodeError):
    LOGGER.warning(
      'Failed to parse example_request JSON; using empty defaults',
      exc_info=True,
    )
    example = {}

  llm_cache_scope = 'llm:unknown'
  if llm_request_builder_module is not None and hasattr(llm_request_builder_module, 'get_llm_cache_scope'):
    llm_cache_scope = llm_request_builder_module.get_llm_cache_scope()

  block2_capability = default_registry().capability(
    'block2_dmrg', namespace='molecular.active_space_solver'
  )
  block2_dependency = (
    block2_capability.metadata.get('optional_dependency', 'block2')
    if block2_capability is not None
    else 'block2'
  )
  dmet_contract = dmet_ui_contract()

  return HTML_PAGE.format(
    default_atom='',
    default_work_dir_json=json.dumps(str(resolve_work_dir()), ensure_ascii=False),
    default_request=html.escape(example.get('request', '')),
    task_family_options=_build_options(TASK_FAMILY_OPTIONS, example.get('task_type', 'molecular')),
    basis_options=_build_options(BASIS_OPTIONS, example.get('basis', BASIS_OPTIONS[0])),
    auxbasis_options=_build_options(AUXBASIS_OPTIONS, '__off__'),
    auxbasis_recommendations_json=json.dumps(DENSITY_FITTING_AUXBASIS_RECOMMENDATIONS, ensure_ascii=False),
    method_options=_build_options(METHOD_OPTIONS, example.get('method', METHOD_OPTIONS[0][0])),
    job_options=_build_options(JOB_OPTIONS, example.get('job', 'single_point')),
    xc_options=_build_options(XC_OPTIONS, example.get('xc', XC_OPTIONS[0])),
    model_solver_options=_build_options(MODEL_SOLVER_OPTIONS, 'fci'),
    model_dmet_provider_options=_build_options(
        [(item['id'], item['label']) for item in dmet_contract['model']['providers']],
        dmet_contract['model']['default_provider'],
    ),
    dmet_ui_contract_json=json.dumps(dmet_contract, ensure_ascii=False).replace('<', '\\u003c'),
    periodic_dmet_controls=_periodic_dmet_controls(dmet_contract['periodic']),
    periodic_dmet_impurity_solver_options=_build_options(
        [(name, name.upper()) for name in dmet_contract['periodic']['impurity_solvers']],
        dmet_contract['periodic']['defaults']['impurity_solver'],
    ),
    model_dmet_reference_density_options=_build_options(
        DMET_REFERENCE_DENSITY_OPTIONS,
        'pm',
    ),
    periodic_method_options=_build_options(PERIODIC_METHOD_OPTIONS, 'dft'),
    periodic_correlation_options=_build_options(PERIODIC_CORRELATION_OPTIONS, 'none'),
    periodic_dmft_impurity_solver_options=_build_options(
        PERIODIC_DMFT_IMPURITY_SOLVER_OPTIONS,
        'cc',
    ),
    periodic_dmft_localization_options=_build_options(
        PERIODIC_DMFT_LOCALIZATION_OPTIONS,
        'iao',
    ),
    periodic_basis_options=_build_options(PERIODIC_BASIS_OPTIONS, DEFAULT_PERIODIC_BASIS_SET),
    periodic_pseudo_options=_build_options(PERIODIC_PSEUDO_OPTIONS, 'gth-pbe'),
    periodic_xc_options=_build_options(PERIODIC_XC_OPTIONS, 'pbe'),
    periodic_density_fitting_options=_build_options(PERIODIC_DENSITY_FITTING_OPTIONS, 'fft'),
    periodic_kpoint_scheme_options=_build_options(PERIODIC_KPOINT_SCHEME_OPTIONS, 'gamma_centered'),
    periodic_band_path_mode_options=_build_options(PERIODIC_BAND_PATH_MODE_OPTIONS, 'auto'),
    periodic_smearing_options=_build_options(PERIODIC_SMEARING_OPTIONS, 'none'),
    periodic_exxdiv_options=_build_options(PERIODIC_EXXDIV_OPTIONS, 'ewald'),
    localization_method_options=_build_options(LOCALIZATION_METHOD_OPTIONS, 'none'),
    active_space_method_options=_build_options(ACTIVE_SPACE_METHOD_OPTIONS, 'manual'),
    active_space_solver_options=_build_options(ACTIVE_SPACE_SOLVER_OPTIONS, 'fci'),
    block2_dependency=html.escape(str(block2_dependency)),
    output_options=_build_output_options(example.get('outputs', []), OUTPUT_OPTIONS),
    model_output_options=_build_output_options([], MODEL_OUTPUT_OPTIONS),
    periodic_output_options=_build_output_options(['energy', 'band_gap', 'fermi_energy'], PERIODIC_OUTPUT_OPTIONS),
    default_molecular_outputs_json=json.dumps(list(DEFAULT_ANALYSIS), ensure_ascii=False),
    default_periodic_outputs_json=json.dumps(['energy', 'band_gap', 'fermi_energy'], ensure_ascii=False),
    default_periodic_basis_json=json.dumps(DEFAULT_PERIODIC_BASIS_SET, ensure_ascii=False),
    ui_strings_json=json.dumps(UI_STRINGS, ensure_ascii=False),
    llm_cache_scope=json.dumps(llm_cache_scope, ensure_ascii=False),
  )
