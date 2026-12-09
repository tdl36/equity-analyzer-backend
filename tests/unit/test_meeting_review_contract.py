import copy
import unittest
import meeting_review_contract as r

SOURCE='Question: Could this be a concessions strategy? Reply: I do not know. Savings may improve if demand holds.'

def package():
    return {'sections':{'investor_note':'Savings will improve.','quick_take':'Savings will improve.',
                        'meeting_notes':'Savings may improve.','meeting_assessment':'The reply was partial.',
                        'followup_questions':'How much?','private_review':'No source issues.'},
            'qaEntries':[{'id':'Q1','question':'Could this be a concessions strategy?',
                          'question_anchor':'Could this be a concessions strategy?',
                          'answer_anchor':'I do not know.','visibility':'public','detailed':'No answer on strategy. Savings may improve if demand holds.',
                          'working':'No answer on strategy; savings conditional.','concise':'No answer on strategy.'}]}

def bind(source,text):
    if text not in source:raise ValueError('Invented evidence')
    return text

def finding(target='quick_take',kind='qualification',quote='Savings will improve.'):
    return {'target':target,'kind':kind,'outputQuote':quote,'expectedMeaning':'Savings remain conditional on demand.',
            'impact':'An expected result is presented as certain.','sourceAnchors':['Savings may improve if demand holds.']}

def reviewed(p=None, f=None):
    p=p or package();contract=r.freeze(SOURCE,p)
    raw={'coverage':[{'id':'Q1','status':'covered','reason':'Question and reply present.'}],'findings':[f or finding()]}
    return p,contract,r.review(SOURCE,p,contract,raw,bind)

class ReviewContractTests(unittest.TestCase):
    def test_optional_detail_has_no_edit_authority_in_short_view(self):
        p,c,review=reviewed(f=finding(kind='omitted_detail'))
        self.assertFalse(review['findings'][0]['repairEligible'])
        decisions=r.adjudicate(SOURCE,review,{'decisions':[]},bind)
        f=review['findings'][0]
        with self.assertRaisesRegex(ValueError,'optional'):
            r.authorize(p,review,decisions,{'patches':[{'findingId':f['id'],'target':f['target'],'before':f['outputQuote'],'after':'Longer'}]})
        # An actual meaning-changing qualification in the same view still blocks.
        p,c,review=reviewed();self.assertTrue(review['findings'][0]['repairEligible'])

    def test_speculative_question_is_not_privacy_cleanup(self):
        p=package();f=finding('qa:Q1:question','privacy',p['qaEntries'][0]['question'])
        with self.assertRaisesRegex(ValueError,'Questions cannot'):reviewed(p,f)
        _,_,review=reviewed(p,{**f,'kind':'editorial'})
        self.assertFalse(review['findings'][0]['repairEligible'])

    def test_source_quotation_alone_never_authorizes_rewrite(self):
        p,c,review=reviewed();f=review['findings'][0]
        for verdict in ('rejected','uncertain'):
            decisions=r.adjudicate(SOURCE,review,{'decisions':[{'findingId':f['id'],'verdict':verdict,'reason':'Original does not justify the proposed edit.','sourceAnchors':f['sourceAnchors']}]},bind)
            with self.assertRaises(ValueError):r.authorize(p,review,decisions,{'patches':[{'findingId':f['id'],'target':'quick_take','before':f['outputQuote'],'after':'Changed'}]})
            self.assertEqual(r.outcome(review,decisions,None)['passed'],verdict=='rejected')

    def test_repair_scope_and_package_are_bound(self):
        p,c,review=reviewed();f=review['findings'][0]
        decisions=r.adjudicate(SOURCE,review,{'decisions':[{'findingId':f['id'],'verdict':'confirmed','reason':'Condition dropped.','sourceAnchors':f['sourceAnchors']}]},bind)
        patch={'findingId':f['id'],'target':f['target'],'before':f['outputQuote'],'after':'Savings may improve if demand holds.'}
        r.authorize(p,review,decisions,{'patches':[patch]})
        for changed in [{**patch,'target':'investor_note'},{**patch,'before':'Savings'},{**patch,'findingId':'invented'}]:
            with self.assertRaises(ValueError):r.authorize(p,review,decisions,{'patches':[changed]})
        other=copy.deepcopy(p);other['sections']['quick_take']='Edited since review.'
        with self.assertRaises(ValueError):r.authorize(other,review,decisions,{'patches':[patch]})

    def test_verification_uses_same_ids_and_new_findings_cannot_force_loop(self):
        p,c,review=reviewed();f=review['findings'][0]
        decisions=r.adjudicate(SOURCE,review,{'decisions':[{'findingId':f['id'],'verdict':'confirmed','reason':'Condition dropped.','sourceAnchors':f['sourceAnchors']}]},bind)
        p['sections']['quick_take']='Savings may improve if demand holds.'
        raw={'coverage':review['coverage'],'checks':[{'findingId':f['id'],'status':'fixed','reason':'Condition restored.','sourceAnchors':f['sourceAnchors']}],
             'newFindings':[finding(target='investor_note')]}
        verified=r.verify(SOURCE,p,c,review,decisions,raw,bind)
        self.assertFalse(r.outcome(review,decisions,verified)['passed'])
        new=verified['newFindings'][0]
        with self.assertRaises(ValueError):r.authorize(p,review,decisions,{'patches':[{'findingId':new['id'],'target':'investor_note','before':new['outputQuote'],'after':'New edit'}]})
        raw['checks'][0]['findingId']='new invented ID'
        with self.assertRaises(ValueError):r.verify(SOURCE,p,c,review,decisions,raw,bind)

    def test_frozen_criteria_and_question_inventory_cannot_drift(self):
        p,c,review=reviewed();changed=copy.deepcopy(c);changed['views']['working']='Every anecdote required.'
        with self.assertRaises(ValueError):r.check_contract(SOURCE,p,changed)
        p['qaEntries']=[]
        with self.assertRaises(ValueError):r.check_contract(SOURCE,p,c)
        with self.assertRaises(ValueError):r.coverage({'coverage':[]},package())

    def test_legacy_untyped_audit_cannot_become_edit_authority(self):
        p=package()
        with self.assertRaises(ValueError):r.review(SOURCE,p,r.freeze(SOURCE,p),{'allQuestionsCovered':True,'issues':[]},bind)

    def test_missing_or_unsupported_evidence_is_blocked(self):
        for f in [{**finding(),'sourceAnchors':['fabricated']},{**finding(),'outputQuote':'absent phrase'},{**finding(),'impact':''}]:
            with self.assertRaises(ValueError):reviewed(f=f)

    def test_generated_uncertainty_appendix_is_not_editable_prose(self):
        p=package();p['sections']['private_review']+='\n\n## Exchange-linked source uncertainties\n\nGenerated issue'
        with self.assertRaises(ValueError):reviewed(p,finding('private_review','qualification','Generated issue'))

    def test_verification_rejects_other_review_authority(self):
        p,c,review=reviewed()
        with self.assertRaisesRegex(ValueError,'another review'):
            r.verify(SOURCE,p,c,review,{'reviewHash':'wrong','decisions':[]},{'checks':[],'coverage':review['coverage'],'newFindings':[]},bind)

class ConsistencyTests(unittest.TestCase):
    def test_same_rejected_issue_cannot_reopen_under_another_kind(self):
        p,c,review=reviewed();f=review['findings'][0]
        d=r.adjudicate(SOURCE,review,{'decisions':[{'findingId':f['id'],'verdict':'rejected','reason':'Equivalent wording.','sourceAnchors':f['sourceAnchors']}]},bind)
        new={**f,'kind':'factual_error','id':'another'}
        fresh,settled=r.reconcile_settled([new],review,d)
        self.assertEqual(fresh,[]);self.assertEqual(settled[0]['priorFindingId'],f['id'])
        for changed in [{**new,'outputQuote':'Different wording'},{**new,'sourceAnchors':['New evidence']},{**new,'fieldHash':'changed surrounding meaning'}]:
            self.assertEqual(r.reconcile_settled([changed],review,d)[0],[changed])
    def test_missing_cross_view_checks_block_readiness(self):
        p,c,review=reviewed();f=review['findings'][0]
        d=r.adjudicate(SOURCE,review,{'decisions':[{'findingId':f['id'],'verdict':'confirmed','reason':'Condition missing','sourceAnchors':f['sourceAnchors']}]},bind)
        obligations=r.cross_view_obligations(p,review,d)
        self.assertIn('qa:Q1:working',obligations[0]['targets'])
        self.assertIn('meeting_assessment',obligations[0]['targets'])
        rows=r.cross_view_checks(p,review,d,{})
        self.assertEqual(rows[0]['status'],'uncertain')
        with self.assertRaises(ValueError):r.cross_view_checks(p,review,d,{'crossViewChecks':[{'findingId':f['id'],'checkedTargets':['quick_take'],'status':'consistent','reason':'checked'}]})
    def test_question_attribution_normalization_keeps_authority_narrow(self):
        p=package();_,_,review=reviewed(p,finding('qa:Q1:question','attribution',p['qaEntries'][0]['question']))
        self.assertEqual(review['findings'][0]['kind'],'question_meaning')
        self.assertEqual(review['findings'][0]['originalKind'],'attribution')
