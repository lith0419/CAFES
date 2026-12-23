const INITIAL_STUDY_SPEC = blankStudySpecForSystem('molecular');
const savedStudyLocation = takeSavedStudyLocation();
const executionTargetsReady = initializeExecutionTargetSelect();
document.getElementById('study-spec').value = prettyJson(INITIAL_STUDY_SPEC);
syncStudySystemFromSpec(INITIAL_STUDY_SPEC);
document.getElementById('study-mode').value = 'adaptive';
document.getElementById('adaptive-initial-scan-strategy').value = 'auto';
document.getElementById('load-example').addEventListener('click', loadExampleForSelectedSystem);
document.getElementById('draft-with-llm').addEventListener('click', draftWithLlm);
document.getElementById('build-plan').addEventListener('click', buildPlan);
document.getElementById('run-study').addEventListener('click', runStudy);
document.getElementById('stop-saved-study').addEventListener('click', stopSavedStudy);
document.getElementById('review-gate').addEventListener('click', handleReviewGateAction);
document.getElementById('analyze-study-results').addEventListener('click', analyzeStudyResults);
document.getElementById('extract-study-wiki-candidates').addEventListener('click', () => extractStudyWikiCandidates());
document.getElementById('suggest-plots').addEventListener('click', suggestPostprocessPlots);
document.getElementById('generate-default-plots').addEventListener('click', () => runPostprocessing([], { inferDefault: true }));
document.getElementById('generate-selected-plots').addEventListener('click', () => runPostprocessing());
document.getElementById('generate-hamiltonian-dataset').addEventListener('click', generateHamiltonianDataset);
document.getElementById('collect-hamiltonian-dataset').addEventListener('click', collectHamiltonianDataset);
document.getElementById('select-energy-frames').addEventListener('click', selectEnergyFrames);
document.getElementById('add-custom-plot').addEventListener('click', addCustomPlotSpec);
document.getElementById('custom-plot-tool').addEventListener('input', updateCustomPlotControls);
document.getElementById('task-session-select').addEventListener('change', (event) => switchTaskSession(event.target.value));
document.getElementById('new-task').addEventListener('click', () => {
  createTaskSession({ inheritWorkDir: true });
});
document.getElementById('study-system').addEventListener('change', handleStudySystemChange);
document.getElementById('planner-template').addEventListener('change', handlePlannerTemplateChange);
document.getElementById('study-mode').addEventListener('change', handleStudyModeChange);
document.getElementById('planner-grid-refinement').addEventListener('change', handleGridRefinementChange);
document.getElementById('lattice-scan-expanded').addEventListener('change', handleLatticeSizeScan);
['lattice-scan-Lx', 'lattice-scan-Ly'].forEach(id => {
  document.getElementById(id).addEventListener('change', handleLatticeSizeScan);
});
document.getElementById('dataset-seed-file').addEventListener('change', handleDatasetSeedFileChange);
[
  'dataset-id',
  'dataset-name',
  'dataset-split-protocol',
  'dataset-split-seed',
].forEach((id) => {
  document.getElementById(id).addEventListener('input', handleDatasetConfigurationChange);
});
document.getElementById('adaptive-initial-scan-strategy').addEventListener('change', handleStudyModeChange);
document.getElementById('adaptive-active-space-solver').addEventListener('change', () => {
  syncAdaptiveActiveSpaceControls();
  handleStudyModeChange();
});
document.getElementById('adaptive-active-space-localization').addEventListener('change', handleStudyModeChange);
document.getElementById('adaptive-orbital-ordering').addEventListener('change', () => {
  syncAdaptiveActiveSpaceControls();
  handleStudyModeChange();
});
document.getElementById('adaptive-manual-orbital-order').addEventListener('input', handleStudyModeChange);
document.getElementById('top-open-model-builder').addEventListener('click', openModelBuilder);
document.getElementById('open-model-builder').addEventListener('click', openModelBuilder);
document.getElementById('preview-model-hamiltonian').addEventListener('click', previewModelHamiltonianStructure);
[
  'planner-model-solver',
  'planner-dmet-provider',
  'planner-dmet-execution-mode',
  'planner-dmet-fragment-definition',
  'planner-dmet-impurity-shape',
  'planner-dmet-impurity-size',
  'planner-dmet-impurity-solver',
  'planner-dmet-ccsd-beta',
  'planner-dmet-block2-preset',
  'planner-dmet-block2-ordering',
  'planner-dmet-reference',
  'planner-dmet-reference-density',
  'planner-dmet-interacting-bath',
  'planner-dmet-max-iterations',
  'planner-dmet-mixing',
  'planner-dmet-seed-bias',
  'planner-dmet-bath-policy',
  'planner-dmet-energy-tolerance',
  'planner-dmet-density-tolerance',
].forEach((id) => {
  document.getElementById(id).addEventListener('change', handlePlannerModelSolverControlsChange);
});
document.getElementById('work-dir').addEventListener('input', () => {
  updateEffectiveWorkDir();
  snapshotCurrentTaskSession();
});
document.getElementById('study-spec').addEventListener('input', () => {
  installFullStudyPlan(null);
  currentAdaptivePreview = null;
  currentAnalysisRows = [];
  syncStudySystemFromSpec();
  setStatus('run-status', 'Plan changed. Build before running.');
  renderAdaptiveState(null);
  updateActiveTaskSessionStatus('draft');
  snapshotCurrentTaskSession();
});
window.addEventListener('message', handleBuilderMessage);
// Changes in controls can precede the corresponding StudySpec update (e.g. editing a grid tolerance).
window.addEventListener('input', event => {
  const session = activeTaskSession();
  if (!session || event.target.id === 'goal' || currentSavedStudy) return;
  if (event.target.closest('#study-inputs') || [
    'work-dir', 'execution-target', 'resource-profile', 'study-system', 'study-mode', 'planner-template', 'study-spec',
  ].includes(event.target.id) || event.target.id.startsWith('adaptive-')) {
    session.inputRevision = (session.inputRevision || 0) + 1;
    setStatus('draft-status', '');
    setStatus('run-status', 'Inputs changed. Build the updated plan before running.');
  }
});
updateEffectiveWorkDir();
syncDatasetTemplateControls();
syncAdaptiveActiveSpaceControls();
renderPlanSummary(null);
document.getElementById('run-study').disabled = true;
document.getElementById('analyze-study-results').disabled = true;
document.getElementById('suggest-plots').disabled = true;
document.getElementById('generate-default-plots').disabled = true;
document.getElementById('generate-selected-plots').disabled = true;
document.getElementById('generate-hamiltonian-dataset').disabled = true;
document.getElementById('collect-hamiltonian-dataset').disabled = true;
renderPlannerChat();
resetModelPreview();
resetPostprocessing();
updateCustomPlotControls();
const initialTaskSession = createTaskSession({
  studySpec: INITIAL_STUDY_SPEC,
  snapshotExisting: false,
  silent: true,
  inheritWorkDir: true,
});
document.getElementById('open-saved-study').addEventListener('click', () => openSavedStudy());
document.getElementById('saved-study-select').addEventListener('change', syncSelectedStudyButton);
document.getElementById('open-selected-study').addEventListener('click', openSelectedStudy);
// Saved Studies are listed only when the panel is shown, and again when the
// work directory or execution target that defines the list changes.
document.getElementById('saved-studies-panel').addEventListener('toggle', listSavedStudiesIfShown);
document.getElementById('work-dir').addEventListener('change', listSavedStudiesIfShown);
document.getElementById('execution-target').addEventListener('change', listSavedStudiesIfShown);
loadReportExamples();
document.getElementById('refresh-saved-study').addEventListener('click', () => refreshSavedStudy());
document.getElementById('collect-saved-study').addEventListener('click', collectSavedStudy);
executionTargetsReady.then(() => {
  if (savedStudyLocation && activeTaskSession() === initialTaskSession) {
    return openSavedStudy(savedStudyLocation);
  }
});
